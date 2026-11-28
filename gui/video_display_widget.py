# gui/video_display_widget.py
# Виджет для отображения видео, масштабирования, панорамирования и отрисовки пользовательских линий.
# Управляет всеми параметрами обработки, режимами, статистикой, воспроизведением и сохранением кадров.

from PyQt5.QtWidgets import QLabel, QSizePolicy, QFrame, QVBoxLayout, QFileDialog, QMessageBox
import os
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QImage, QPixmap
import cv2
import numpy as np
import re
from concurrent.futures import ThreadPoolExecutor
from management_fun import VideoManager
from user_line import UserLineManager
from canny2 import canny_enhanced_detection, apply_hough_lines, reduce_mask_resolution
import time

USE_CV2_CANNY = True  # True: быстро, False: старый alg

class VideoDisplayWidget(QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.manager = VideoManager()
        self.user_lines = UserLineManager()
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.current_frame = None
        self.tracking_enabled = False
        self.auto_perp_cutline_enabled = False
        self.auto_perp_roi_half = 40
        self.auto_perp_min_edge_pts = 15
        self.auto_perp_max_angle_deg = 5
        self.auto_perp_smooth_alpha = 0.85
        self._prev_gray_full_for_tracking = None
        self._lines_to_center = []  # line_id ожидающие однократного центрирования
        self.is_panning = False
        self.last_mouse_pos = None
        self.cap = None
        self.frame_sequence = None # Список файлов кадров
        self.sequence_index = 0 # Индекс текущего кадра
        self.is_playing = False
        self.auto_params_mode = False
        self.gradient_median = None
        self.gradient_std = None
        self.gradient_magnitude = None  # полный массив для перцентильного подбора
        # Параметры двойного перцентиля (можно менять извне)
        self.perp_high = 82   # перцентиль для high_thresh
        self.perp_low = 40    # перцентиль для low_thresh
        self.plot_panel = None
        self._seq_executor = ThreadPoolExecutor(max_workers=1)
        self._seq_future = None
        self._seq_future_index = None
        # Для истории ширины по линиям (неограниченное количество)
        # Используем словарь {line_id: [width_history]} для хранения истории по уникальным ID
        self.width_history = {}  # словарь {line_id: [w1, w2, ...]}
        self.line_start_frames = {}  # словарь {line_id: start_frame} - кадр начала для каждой линии
        self.um_per_px = 1.0
        self.current_frame_number = 0  # номер текущего кадра
        # Настройка QLabel для отображения видео
        self.video_label = QLabel("Выберите видео для начала")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setStyleSheet("background-color: black; color: white;")
        self.video_label.setMinimumSize(800, 600)
        self.video_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.video_label.setScaledContents(False)
        self.video_label.setMouseTracking(True)
        self.video_label.installEventFilter(self)
        self.fps = 1.0  # FPS по умолчанию
        self.video_duration = 0  # Длительность видео в секундах
        layout = QVBoxLayout()
        layout.addWidget(self.video_label)
        self.setLayout(layout)
        # --- Кэш для Canny и градиентов ---
        self._cache = {
            'frame': None,
            'sigma': None,
            'low_thresh': None,
            'high_thresh': None,
            'edges_mask': None,
            'gradient_median': None,
            'gradient_std': None
        }

        try:
            self.user_lines.auto_perp_roi_half = self.auto_perp_roi_half
            self.user_lines.auto_perp_min_edge_pts = self.auto_perp_min_edge_pts
            self.user_lines.auto_perp_max_angle_deg = self.auto_perp_max_angle_deg
            self.user_lines.auto_perp_smooth_alpha = 0.9625
            self.user_lines.auto_perp_angle_buf_size = 7
            self.user_lines.auto_perp_len_update_interval = 30
            self.user_lines.auto_perp_max_total_deg = 45
        except Exception:
            pass

    def eventFilter(self, obj, event):
        # Обработка событий мыши для QLabel видео
        if obj == self.video_label and (self.cap is not None or self.frame_sequence is not None):
            if event.type() == event.Wheel:
                # Масштабирование колесом мыши
                delta = event.angleDelta().y()
                if delta > 0:
                    new_zoom = min(5.0, self.manager.zoom_factor + 0.1)
                else:
                    new_zoom = max(1.0, self.manager.zoom_factor - 0.1)
                self.set_zoom(new_zoom)
                parent = self.parent()
                if parent is not None and hasattr(parent, 'controls_panel'):
                    try:
                        parent.controls_panel.sync_controls()
                    except Exception:
                        pass
                return True
            elif event.type() == event.MouseButtonPress and event.button() == Qt.RightButton:
                # Начало панорамирования
                self.is_panning = True
                self.last_mouse_pos = event.pos()
                return True
            elif event.type() == event.MouseMove and self.is_panning:
                # Панорамирование
                if self.last_mouse_pos:
                    current_pos = event.pos()
                    pm = self.video_label.pixmap()
                    pm_w = pm.width() if pm is not None and not pm.isNull() else self.video_label.width()
                    pm_h = pm.height() if pm is not None and not pm.isNull() else self.video_label.height()
                    pm_w = max(1, pm_w)
                    pm_h = max(1, pm_h)
                    dx = (current_pos.x() - self.last_mouse_pos.x()) / pm_w
                    dy = (current_pos.y() - self.last_mouse_pos.y()) / pm_h
                    self.manager.pan_x -= dx / self.manager.zoom_factor
                    self.manager.pan_y -= dy / self.manager.zoom_factor
                    self.manager.pan_x = max(0, min(1, self.manager.pan_x))
                    self.manager.pan_y = max(0, min(1, self.manager.pan_y))
                    self.last_mouse_pos = current_pos
                    self.redraw_current_frame()
                return True
            elif event.type() == event.MouseButtonRelease and event.button() == Qt.RightButton:
                # Конец панорамирования
                self.is_panning = False
                self.last_mouse_pos = None
                return True
            # Добавление пользовательской линии по ЛКМ
            if event.type() == event.MouseButtonPress and event.button() == Qt.LeftButton:
                pos = event.pos()
                if self.current_frame is not None:
                    orig_h, orig_w = self.current_frame.shape[:2]
                    zoom_params = self._get_current_zoom_params(orig_w, orig_h)
                    pt = self._map_label_pos_to_image_point(pos, zoom_params)
                    if pt is None:
                        return True
                    if self.user_lines.temp_start is None:
                        self.user_lines.start_line(pt)
                    else:
                        line_id = self.user_lines.finish_line(pt)
                        # Запоминаем кадр создания линии для правильного start_frame
                        if line_id is not None:
                            self.line_start_frames[line_id] = self.current_frame_number
                            # Ставим в очередь на однократное центрирование по маске
                            if not hasattr(self, '_lines_to_center'):
                                self._lines_to_center = []
                            self._lines_to_center.append(line_id)
                            if self.tracking_enabled and self.current_frame is not None:
                                self.user_lines.init_track_for_line(line_id, self.current_frame)
                        self.redraw_current_frame()
                return True
            # Удаление ближайшей линии по клику колесиком
            if event.type() == event.MouseButtonPress and event.button() == Qt.MiddleButton:
                pos = event.pos()
                if self.current_frame is not None:
                    orig_h, orig_w = self.current_frame.shape[:2]
                    zoom_params = self._get_current_zoom_params(orig_w, orig_h)
                    pt = self._map_label_pos_to_image_point(pos, zoom_params)
                    if pt is None:
                        return True
                    removed = self.user_lines.remove_nearest_line(pt)
                    if removed:
                        self.redraw_current_frame()
                return True
        return super().eventFilter(obj, event)

    def _map_label_pos_to_image_point(self, pos, zoom_params):
        pm = self.video_label.pixmap()
        label_w = self.video_label.width()
        label_h = self.video_label.height()
        if pm is None or pm.isNull():
            pm_w = label_w
            pm_h = label_h
            x_off = 0
            y_off = 0
        else:
            pm_w = pm.width()
            pm_h = pm.height()
            x_off = max(0, int((label_w - pm_w) / 2))
            y_off = max(0, int((label_h - pm_h) / 2))
        if pm_w <= 0 or pm_h <= 0:
            return None
        x = pos.x() - x_off
        y = pos.y() - y_off
        if x < 0 or y < 0 or x >= pm_w or y >= pm_h:
            return None
        x_in_view = x / pm_w * zoom_params['display_width']
        y_in_view = y / pm_h * zoom_params['display_height']
        x_img = zoom_params['x1'] + x_in_view / zoom_params['display_width'] * zoom_params['view_width']
        y_img = zoom_params['y1'] + y_in_view / zoom_params['display_height'] * zoom_params['view_height']
        return (int(x_img), int(y_img))

    # --- Методы управления видео ---
    @staticmethod
    def _natural_sort_key(text):
        return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', text)]

    @staticmethod
    def _imread_unicode(path):
        try:
            data = np.fromfile(path, dtype=np.uint8)
            if data.size == 0:
                return None
            return cv2.imdecode(data, cv2.IMREAD_COLOR)
        except Exception:
            return None

    def _stop_playback(self):
        self.is_playing = False
        try:
            self.timer.stop()
        except Exception:
            pass

    def _release_cap(self):
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
        self.cap = None

    def _cancel_sequence_prefetch(self):
        fut = getattr(self, '_seq_future', None)
        if fut is not None:
            try:
                fut.cancel()
            except Exception:
                pass
        self._seq_future = None
        self._seq_future_index = None

    def closeEvent(self, event):
        self._stop_playback()
        self._cancel_sequence_prefetch()
        self._release_cap()
        try:
            self._seq_executor.shutdown(wait=False, cancel_futures=True)
        except TypeError:
            self._seq_executor.shutdown(wait=False)
        except Exception:
            pass
        super().closeEvent(event)

    def open_video(self):
        file_name, _ = QFileDialog.getOpenFileName(self, "Выберите видео файл", "", "Видео файлы (*.mp4 *.avi *.mov);;Все файлы (*)")
        if file_name:
            self._stop_playback()
            self._cancel_sequence_prefetch()
            self._release_cap()
            self.frame_sequence = None # Disable image sequence mode
            self.sequence_index = 0
            self._cache['cache_key'] = None
            self._last_view = None
            self._prev_gray_full_for_tracking = None
            self.cap = cv2.VideoCapture(file_name)
            if not self.cap.isOpened():
                self.video_label.setText("Ошибка открытия видео")
                return
            # Получаем FPS и длительность видео
            self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 1.0
            total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.video_duration = total_frames / self.fps if self.fps > 0 else 0
            # Передаем FPS в plot_panel
            if self.plot_panel:
                self.plot_panel.set_fps(self.fps)
            ret, frame = self.cap.read()
            if ret:
                self.current_frame = frame.copy()
                self.current_frame_number = 1  # Первый кадр
                self.user_lines.clear()
                self._reset_width_history()
                self.process_and_display_frame(frame, force_recompute=True)
            self.is_playing = False

    def open_image_sequence(self):
        folder = QFileDialog.getExistingDirectory(self, "Выберите папку с кадрами")
        if not folder:
            return
        try:
            files = [f for f in os.listdir(folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        except Exception:
            QMessageBox.warning(self, "Ошибка", "Не удалось прочитать содержимое папки")
            return
        files.sort(key=self._natural_sort_key)
        image_files = [os.path.join(folder, f) for f in files]
        if not image_files:
            QMessageBox.warning(self, "Нет кадров", "В выбранной папке нет картинок .png/.jpg")
            return
        self._stop_playback()
        self._release_cap()
        self._cancel_sequence_prefetch()
        self.frame_sequence = image_files
        self.sequence_index = 0
        self._cache['cache_key'] = None
        self._last_view = None
        self._prev_gray_full_for_tracking = None
        self.fps = 25
        self.video_duration = len(image_files) / self.fps if self.fps > 0 else 0
        if self.plot_panel:
            self.plot_panel.set_fps(self.fps)
        frame = self._imread_unicode(self.frame_sequence[0])
        if frame is None:
            QMessageBox.warning(self, "Ошибка", "Не удалось прочитать первый кадр")
            return
        self.current_frame = frame.copy()
        self.current_frame_number = 1
        self.user_lines.clear()
        self._reset_width_history()
        self.process_and_display_frame(frame, force_recompute=True)
        if len(self.frame_sequence) > 1:
            next_idx = 1
            should_start_prefetch = (
                self._seq_future is None or
                getattr(self._seq_future, 'done', lambda: True)()
            )
            if should_start_prefetch:
                self._seq_future = self._seq_executor.submit(self._imread_unicode, self.frame_sequence[next_idx])
                self._seq_future_index = next_idx
        self.is_playing = False

    def get_time_in_seconds(self, frame_number):
        """Конвертирует номер кадра в время в секундах"""
        return frame_number / self.fps if self.fps > 0 else frame_number

    def play_pause(self):
        if self.cap is None and self.frame_sequence is None:
            return
        self.is_playing = not self.is_playing
        if self.is_playing:
            # Очищаем кеш при начале воспроизведения
            self._cache['cache_key'] = None
            interval_ms = int(1000 / self.fps) if self.fps and self.fps > 0 else 33
            interval_ms = max(1, interval_ms)
            self.timer.start(interval_ms)
        else:
            self.timer.stop()

    def save_frame(self):
        if self.current_frame is not None:
            self.manager.save_current_frame(self.current_frame)

    def update_frame(self):
        if self.cap is not None and self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self.current_frame_number = 0
                self._prev_gray_full_for_tracking = None
                return
            self.current_frame = frame.copy()
            self.current_frame_number += 1
            self.process_and_display_frame(frame)
        elif self.frame_sequence is not None:
            if self.sequence_index >= len(self.frame_sequence):
                self.sequence_index = 0
                self._prev_gray_full_for_tracking = None
            idx = self.sequence_index
            frame = None
            if self._seq_future is not None and self._seq_future_index == idx and self._seq_future.done():
                try:
                    frame = self._seq_future.result()
                except Exception:
                    frame = None
            if frame is None:
                frame = self._imread_unicode(self.frame_sequence[idx])
            if frame is not None:
                self.current_frame = frame.copy()
                self.current_frame_number = idx + 1
                self.process_and_display_frame(frame)
            if len(self.frame_sequence) > 0:
                next_idx = (idx + 1) % len(self.frame_sequence)
                should_start_prefetch = (
                    self._seq_future is None or
                    getattr(self._seq_future, 'done', lambda: True)()
                )
                if should_start_prefetch and self._seq_future_index != next_idx:
                    self._seq_future = self._seq_executor.submit(self._imread_unicode, self.frame_sequence[next_idx])
                    self._seq_future_index = next_idx
            self.sequence_index += 1

    def redraw_current_frame(self):
        if self.current_frame is not None:
            # При ручном обновлении всегда пересчитываем
            self.process_and_display_frame(self.current_frame, force_recompute=True)

    # --- Методы управления параметрами ---
    def set_sigma(self, sigma):
        self.manager.edge_params['sigma'] = sigma
        self.redraw_current_frame()

    def set_low_thresh(self, low):
        self.manager.edge_params['low_thresh'] = low
        self.redraw_current_frame()

    def set_high_thresh(self, high):
        self.manager.edge_params['high_thresh'] = high
        self.redraw_current_frame()

    def set_zoom(self, zoom):
        self.manager.zoom_factor = zoom
        self.redraw_current_frame()

    def set_um_per_px(self, um_per_px):
        try:
            value = float(um_per_px)
        except Exception:
            return
        if value <= 0:
            return
        self.um_per_px = value
        if self.plot_panel:
            try:
                self.plot_panel.update_plot()
            except Exception:
                pass

    def reset_pan(self):
        self.manager.pan_x = 0.5
        self.manager.pan_y = 0.5
        self.redraw_current_frame()

    # --- Методы для авто/ручного режима ---
    def set_auto_params_mode(self, enabled):
        self.auto_params_mode = enabled
        self.redraw_current_frame()

    def suggest_thresholds(self):
        mag = getattr(self, 'gradient_magnitude', None)
        if mag is not None and mag.size > 0:
            # Двойной перцентиль: считаем только по ненулевым градиентам (отбрасываем плоский фон)
            nonzero = mag[mag > 1.0]
            if nonzero.size > 50:
                high_thresh = float(np.percentile(nonzero, getattr(self, 'perp_high', 82)))
                low_thresh = float(np.percentile(nonzero, getattr(self, 'perp_low', 40)))
                high_thresh = float(np.clip(high_thresh, 1.0, 255.0))
                low_thresh = float(np.clip(low_thresh, 0.0, high_thresh * 0.9))
                self.set_high_thresh(high_thresh)
                self.set_low_thresh(low_thresh)
                return low_thresh, high_thresh

        # Fallback на старый метод если нет данных
        if self.gradient_median is None or self.gradient_std is None:
            return None, None
        high_thresh = min(255, self.gradient_median + 2.2 * self.gradient_std)
        low_thresh = min(255, self.gradient_median + 1.3 * self.gradient_std)
        if low_thresh > high_thresh:
            low_thresh = 0.8 * high_thresh
        self.set_high_thresh(high_thresh)
        self.set_low_thresh(low_thresh)
        return low_thresh, high_thresh

    # --- Основная обработка кадра и расчет статистики ---
    def process_and_display_frame(self, frame, force_recompute=False):
        # При воспроизведении всегда обрабатываем кадр, кеш не используем
        if not self.is_playing and not force_recompute and not self._view_changed():
            return

        try:
            if len(frame.shape) == 3:
                curr_gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            else:
                curr_gray_full = frame
        except Exception:
            curr_gray_full = None
        if self.tracking_enabled:
            if (not force_recompute) and self._prev_gray_full_for_tracking is not None:
                try:
                    self.user_lines.update_tracks(self._prev_gray_full_for_tracking, curr_gray_full, frame.shape)
                except Exception:
                    pass
            self._prev_gray_full_for_tracking = curr_gray_full
        else:
            self._prev_gray_full_for_tracking = None

        zoom_params = self._get_current_zoom_params(frame.shape[1], frame.shape[0])
        x1, y1 = int(zoom_params['x1']), int(zoom_params['y1'])
        view_width, view_height = zoom_params['view_width'], zoom_params['view_height']
        orig_h, orig_w = frame.shape[:2]
        x2 = min(orig_w, x1 + int(view_width))
        y2 = min(orig_h, y1 + int(view_height))
        view_frame = frame[y1:y2, x1:x2].copy()
        display_frame = cv2.resize(view_frame, (zoom_params['display_width'], zoom_params['display_height']))
        params = self.manager.edge_params
        
        # Кеш работает только когда видео на паузе (для одного кадра при изменении параметров)
        # При воспроизведении кадры разные, кеш не нужен
        use_cache = not self.is_playing and not force_recompute
        cache_key = None
        cache_hit = False
        
        if use_cache:
            cache_key = (
                params['sigma'], params['low_thresh'], params['high_thresh'],
                self.manager.clahe_clip_limit, self.manager.bilateral_sigma,
                self.manager.reduce_edge_resolution,
                self.manager.use_hough, self.manager.hough_use_curved_lines,
                self.manager.hough_threshold, self.manager.hough_min_line_length,
                self.manager.hough_max_line_gap, self.manager.hough_angle_threshold,
                self.manager.hough_use_angle_filter, self.manager.hough_contour_approx_epsilon,
                x1, y1, int(view_width), int(view_height)
            )
            cache_hit = (self._cache.get('cache_key', None) == cache_key)
        
        t_ed0 = time.perf_counter()
        if cache_hit and not self.manager.use_hough and not self.manager.reduce_edge_resolution:
            edges_mask_for_measure = self._cache['edges_mask'].copy()
            edges_mask_for_overlay_roi = edges_mask_for_measure
            self.gradient_median = self._cache['gradient_median']
            self.gradient_std = self._cache['gradient_std']
        else:
            if self.manager.reduce_edge_resolution:
                small = cv2.resize(view_frame, (view_frame.shape[1] // 2, view_frame.shape[0] // 2), interpolation=cv2.INTER_AREA)
                self.compute_gradient_statistics(small)
                mask_small = canny_enhanced_detection(
                    small,
                    sigma=params['sigma'],
                    low_thresh=params['low_thresh'],
                    high_thresh=params['high_thresh'],
                    clahe_clip_limit=self.manager.clahe_clip_limit,
                    bilateral_sigma=self.manager.bilateral_sigma
                )
                if mask_small.dtype != np.uint8:
                    mask_small = mask_small.astype(np.uint8)
                if len(mask_small.shape) == 3:
                    mask_small = cv2.cvtColor(mask_small, cv2.COLOR_BGR2GRAY)
                mask_small = (mask_small > 0).astype(np.uint8) * 255

                display_mask_small = mask_small
                edges_mask_for_measure = mask_small
                if self.manager.use_hough:
                    union_small, hough_small, _ = apply_hough_lines(
                        mask_small,
                        threshold=self.manager.hough_threshold,
                        min_line_length=self.manager.hough_min_line_length,
                        max_line_gap=self.manager.hough_max_line_gap,
                        angle_threshold=self.manager.hough_angle_threshold,
                        use_angle_filter=self.manager.hough_use_angle_filter,
                        use_curved_lines=self.manager.hough_use_curved_lines,
                        contour_approx_epsilon=self.manager.hough_contour_approx_epsilon,
                        return_components=True
                    )
                    edges_mask_for_measure = union_small
                    display_mask_small = hough_small

                edges_mask_for_overlay_roi = cv2.resize(
                    display_mask_small,
                    (view_frame.shape[1], view_frame.shape[0]),
                    interpolation=cv2.INTER_NEAREST
                )
            else:
                self.compute_gradient_statistics(view_frame)
                edges_base = canny_enhanced_detection(
                    view_frame,
                    sigma=params['sigma'],
                    low_thresh=params['low_thresh'],
                    high_thresh=params['high_thresh'],
                    clahe_clip_limit=self.manager.clahe_clip_limit,
                    bilateral_sigma=self.manager.bilateral_sigma
                )
                if edges_base.dtype != np.uint8:
                    edges_base = edges_base.astype(np.uint8)
                if len(edges_base.shape) == 3:
                    edges_base = cv2.cvtColor(edges_base, cv2.COLOR_BGR2GRAY)
                edges_base = (edges_base > 0).astype(np.uint8) * 255

                edges_mask_for_measure = edges_base
                edges_mask_for_overlay_roi = edges_base
                if self.manager.use_hough:
                    union_roi, hough_roi, _ = apply_hough_lines(
                        edges_base,
                        threshold=self.manager.hough_threshold,
                        min_line_length=self.manager.hough_min_line_length,
                        max_line_gap=self.manager.hough_max_line_gap,
                        angle_threshold=self.manager.hough_angle_threshold,
                        use_angle_filter=self.manager.hough_use_angle_filter,
                        use_curved_lines=self.manager.hough_use_curved_lines,
                        contour_approx_epsilon=self.manager.hough_contour_approx_epsilon,
                        return_components=True
                    )
                    edges_mask_for_measure = union_roi
                    edges_mask_for_overlay_roi = hough_roi

            if use_cache and not self.manager.use_hough and not self.manager.reduce_edge_resolution:
                self._cache['cache_key'] = cache_key
                self._cache['edges_mask'] = edges_mask_for_measure.copy()
                self._cache['gradient_median'] = self.gradient_median
                self._cache['gradient_std'] = self.gradient_std
        t_ed1 = time.perf_counter()
        print("[EDGE_TIMER_CT] edge_detection: %d ms" % (int((t_ed1-t_ed0)*1000)))

        # overlay на ROI и остальные шаги — как сейчас (без таймеров)
        display_edges_mask = edges_mask_for_overlay_roi
        if display_edges_mask.size > 0:
            display_edges_mask = cv2.resize(display_edges_mask, (zoom_params['display_width'], zoom_params['display_height']), interpolation=cv2.INTER_NEAREST)
        else:
            display_edges_mask = np.zeros((zoom_params['display_height'], zoom_params['display_width']), dtype=np.uint8)
        overlay = np.zeros_like(display_frame)
        overlay[display_edges_mask != 0] = [0, 255, 0]
        output_frame = cv2.addWeighted(display_frame, 1.0, overlay, 0.7, 0)
        lines = self.user_lines.lines
        vessel_widths_dict = None
        cross_points_orig = None
        if lines:
            offsets = (x1, y1)
            mask_shape = edges_mask_for_measure.shape[:2]

            if self.auto_perp_cutline_enabled and self.user_lines.lines:
                try:
                    self.user_lines.auto_correct_lines_perpendicular(
                        edges_mask=edges_mask_for_measure,
                        mask_shape=mask_shape,
                        offsets=offsets,
                        reduce_resolution=self.manager.reduce_edge_resolution
                    )
                except Exception:
                    pass

            # Тяга к центру при включённом трекинге (3%/кадр, очень плавно)
            if self.tracking_enabled and self.user_lines.lines:
                try:
                    self.user_lines.apply_center_pull(
                        edges_mask_for_measure, offsets,
                        self.manager.reduce_edge_resolution
                    )
                except Exception:
                    pass

            # Однократное центрирование новых линий (ставится флаг при finish_line)
            if hasattr(self, '_lines_to_center') and self._lines_to_center:
                still_pending = []
                for lid in list(self._lines_to_center):
                    try:
                        ok = self.user_lines.center_line_on_vessel(
                            lid, edges_mask_for_measure, offsets,
                            self.manager.reduce_edge_resolution
                        )
                    except Exception:
                        ok = False
                    if not ok:
                        still_pending.append(lid)
                self._lines_to_center = still_pending

            lines = self.user_lines.lines
            # Если маска уменьшена, нужно масштабировать координаты линий
            if self.manager.reduce_edge_resolution:
                # Масштабируем координаты линий в соответствии с уменьшенной маской
                lines_roi_formatted = [
                    (lid, (((pt1[0]-x1) // 2, (pt1[1]-y1) // 2), 
                           ((pt2[0]-x1) // 2, (pt2[1]-y1) // 2)))
                    for lid, (pt1, pt2) in lines
                    if 0 <= pt1[0]-x1 < view_width and 0 <= pt1[1]-y1 < view_height and
                       0 <= pt2[0]-x1 < view_width and 0 <= pt2[1]-y1 < view_height
                ]
                mask_shape = edges_mask_for_measure.shape[:2]
            else:
                lines_roi_formatted = [
                    (lid, ((pt1[0]-x1, pt1[1]-y1), (pt2[0]-x1, pt2[1]-y1)))
                    for lid, (pt1, pt2) in lines
                    if 0 <= pt1[0]-x1 < view_width and 0 <= pt1[1]-y1 < view_height and
                       0 <= pt2[0]-x1 < view_width and 0 <= pt2[1]-y1 < view_height
                ]
                mask_shape = edges_mask_for_measure.shape[:2]
            
            vessel_widths_dict, cross_points_orig = self.user_lines.calc_vessel_width_in_original_coords(
                edges_mask_for_measure, mask_shape, lines_override=lines_roi_formatted
            )
            
            # Если маска была уменьшена, масштабируем результаты обратно
            if self.manager.reduce_edge_resolution and vessel_widths_dict:
                # Ширину нужно умножить на 2, а координаты точек пересечения тоже
                scaled_widths = {lid: width * 2 for lid, width in vessel_widths_dict.items()}
                vessel_widths_dict = scaled_widths
                if cross_points_orig:
                    scaled_cross_points = [
                        ((p1[0] * 2, p1[1] * 2) if p1 else None,
                         (p2[0] * 2, p2[1] * 2) if p2 else None)
                        for p1, p2 in cross_points_orig
                    ]
                    cross_points_orig = scaled_cross_points
        if vessel_widths_dict:
            self._sync_width_history(vessel_widths_dict)
        else:
            self._reset_width_history()
        cross_points_display = self._scale_cross_points_to_display(
            cross_points_orig, zoom_params, view_frame.shape[:2], 0, 0) if cross_points_orig else []
        output_frame = self.user_lines.draw_lines(output_frame, zoom_params, cross_points_display)
        for line_id, (pt1, pt2) in lines:
            cx = int((pt1[0] + pt2[0]) / 2) - x1
            cy = int((pt1[1] + pt2[1]) / 2) - y1
            disp_w, disp_h = zoom_params['display_width'], zoom_params['display_height']
            sx = int(cx / view_width * disp_w) if view_width > 0 else 0
            sy = int(cy / view_height * disp_h) if view_height > 0 else 0
            if 0 <= sx < disp_w and 0 <= sy < disp_h:
                cv2.putText(output_frame, f"{line_id}", (sx+10, sy-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,140,255), 2)
        height, width, channel = output_frame.shape
        bytes_per_line = 3 * width
        q_img = QImage(output_frame.data, width, height, bytes_per_line, QImage.Format_RGB888).rgbSwapped()
        pixmap = QPixmap.fromImage(q_img)
        scaled_pixmap = self.scale_pixmap_to_label(pixmap)
        self.video_label.setPixmap(scaled_pixmap)
        self._last_view = (self.manager.zoom_factor, self.manager.pan_x, self.manager.pan_y)

    def compute_gradient_statistics(self, frame):
        if frame is None:
            return
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame
        blurred = cv2.GaussianBlur(gray, (0, 0), self.manager.edge_params['sigma'])
        grad_x = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
        magnitude = np.sqrt(grad_x**2 + grad_y**2)
        self.gradient_median = float(np.median(magnitude))
        self.gradient_std = float(np.std(magnitude))
        # Сохраняем уплощённый массив для перцентильного подбора
        # Даунсэмплим до 50k точек чтобы не хранить большой массив в памяти
        flat = magnitude.ravel()
        if flat.size > 50000:
            step = flat.size // 50000
            flat = flat[::step]
        self.gradient_magnitude = flat
        if self.auto_params_mode:
            self.suggest_thresholds()
    
    def _scale_cross_points_to_display(self, cross_points_orig, zoom_params, orig_shape, x1, y1):
        """Масштабирует cross_points из исходных координат в координаты display_frame"""
        if not cross_points_orig:
            return []
        view_width, view_height = zoom_params['view_width'], zoom_params['view_height']
        disp_w, disp_h = zoom_params['display_width'], zoom_params['display_height']
        orig_h, orig_w = orig_shape
        
        cross_points_display = []
        for cross1, cross2 in cross_points_orig:
            if cross1 is None or cross2 is None:
                cross_points_display.append((None, None))
                continue
            # Конвертируем из исходных координат в display координаты
            cx1, cy1 = cross1
            cx2, cy2 = cross2
            # Проверяем, что точки находятся в видимой области
            x2 = x1 + int(view_width)
            y2 = y1 + int(view_height)
            if (x1 <= cx1 < x2 and y1 <= cy1 < y2 and
                x1 <= cx2 < x2 and y1 <= cy2 < y2):
                # Масштабируем координаты
                sx1 = int((cx1 - x1) / view_width * disp_w) if view_width > 0 else 0
                sy1 = int((cy1 - y1) / view_height * disp_h) if view_height > 0 else 0
                sx2 = int((cx2 - x1) / view_width * disp_w) if view_width > 0 else 0
                sy2 = int((cy2 - y1) / view_height * disp_h) if view_height > 0 else 0
                cross_points_display.append(((sx1, sy1), (sx2, sy2)))
            else:
                cross_points_display.append((None, None))
        return cross_points_display

    # --- Вспомогательные методы ---
    def apply_zoom_and_pan(self, frame):
        height, width = frame.shape[:2]
        view_width = width / self.manager.zoom_factor
        view_height = view_width / (4/3)
        if view_height > height:
            view_height = height
            view_width = view_height * (4/3)
        center_x = int(self.manager.pan_x * width)
        center_y = int(self.manager.pan_y * height)
        x1 = int(center_x - view_width / 2)
        y1 = int(center_y - view_height / 2)
        x1 = max(0, min(x1, width - int(view_width)))
        y1 = max(0, min(y1, height - int(view_height)))
        x2 = int(x1 + view_width)
        y2 = int(y1 + view_height)
        x2 = min(width, x2)
        y2 = min(height, y2)
        view_frame = frame[y1:y2, x1:x2]
        display_width = self.manager.viewport_width
        display_height = self.manager.viewport_height
        display_frame = cv2.resize(view_frame, (display_width, display_height))
        return display_frame

    def scale_pixmap_to_label(self, pixmap):
        if pixmap.isNull():
            return pixmap
        label_width = self.video_label.width()
        label_height = self.video_label.height()
        scaled_pixmap = pixmap.scaled(label_width, label_height, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        return scaled_pixmap

    def _get_current_zoom_params(self, orig_w, orig_h):
        zoom = self.manager.zoom_factor
        pan_x = self.manager.pan_x
        pan_y = self.manager.pan_y
        view_width = orig_w / zoom
        view_height = view_width / (4/3)
        if view_height > orig_h:
            view_height = orig_h
            view_width = view_height * (4/3)
        center_x = int(pan_x * orig_w)
        center_y = int(pan_y * orig_h)
        x1 = int(center_x - view_width / 2)
        y1 = int(center_y - view_height / 2)
        x1 = max(0, min(x1, orig_w - int(view_width)))
        y1 = max(0, min(y1, orig_h - int(view_height)))
        display_width = self.manager.viewport_width
        display_height = self.manager.viewport_height
        return {
            'x1': x1,
            'y1': y1,
            'view_width': view_width,
            'view_height': view_height,
            'display_width': display_width,
            'display_height': display_height
        }

    def set_plot_panel(self, plot_panel):
        self.plot_panel = plot_panel

    def _sync_width_history(self, vessel_widths_dict):
        # Обновляет историю ширины для всех линий по их уникальным ID
        # vessel_widths_dict - словарь {line_id: width}
        for line_id, width in vessel_widths_dict.items():
            # Инициализируем историю для новой линии
            if line_id not in self.width_history:
                self.width_history[line_id] = []
                # Если start_frame еще не установлен (линия была создана до начала измерений),
                # устанавливаем текущий кадр как start_frame
                if line_id not in self.line_start_frames:
                    self.line_start_frames[line_id] = self.current_frame_number
            
            # Фильтруем значение ширины
            filtered_width = self._filter_width_value(width, line_id)
            self.width_history[line_id].append(filtered_width)
        
        # Удаляем истории для линий, которых больше нет
        existing_line_ids = set(vessel_widths_dict.keys())
        line_ids_to_remove = set(self.width_history.keys()) - existing_line_ids
        for line_id in line_ids_to_remove:
            del self.width_history[line_id]
            if line_id in self.line_start_frames:
                del self.line_start_frames[line_id]
        
        # Передаем данные в plot_panel
        if self.plot_panel:
            self.plot_panel.set_data_by_ids(self.width_history, self.line_start_frames)

    def _reset_width_history(self):
        self.width_history = {}
        self.line_start_frames = {}
        if self.plot_panel:
            self.plot_panel.clear_all()

    def _filter_width_value(self, current_width, line_id):
        """
        Фильтрует значение ширины, если оно отличается от предыдущего более чем на 10%
        """
        if line_id not in self.width_history or len(self.width_history[line_id]) == 0:
            # Первое значение для этой линии
            return current_width
        
        previous_width = self.width_history[line_id][-1]
        
        if previous_width == 0:
            # Если предыдущее значение было 0, принимаем текущее
            return current_width
        
        if current_width >= previous_width * 1.2 or current_width <= previous_width * 0.8:
            return previous_width

        return current_width

    def _view_changed(self):
        # Проверяет, изменился ли zoom/pan с прошлого кадра
        curr = (self.manager.zoom_factor, self.manager.pan_x, self.manager.pan_y)
        last = getattr(self, '_last_view', None)
        return last is None or curr != last 
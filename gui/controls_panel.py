# gui/controls_panel.py
# Панель управления для настройки параметров обработки, управления видео и режимами работы.
# Содержит секции с чекбоксами, группбоксами, слайдерами, полями, переключателями режимов и обработку их событий.

from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QGroupBox, QPushButton, QSlider, 
                             QLineEdit, QRadioButton, QButtonGroup, QLabel, QCheckBox, 
                             QHBoxLayout, QGridLayout)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QDoubleValidator
import cv2

class ControlsPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.video_display = parent.video_display if parent else None
        layout = QVBoxLayout()
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)
        self.setLayout(layout)

        # --- Файл ---
        file_group = QGroupBox("Файл")
        file_layout = QVBoxLayout()
        self.select_video_btn = QPushButton("Выбрать видео")
        self.select_video_btn.clicked.connect(self.open_video)
        file_layout.addWidget(self.select_video_btn)
        self.select_folder_btn = QPushButton("Выбрать папку с кадрами")
        self.select_folder_btn.clicked.connect(self.open_image_sequence)
        file_layout.addWidget(self.select_folder_btn)
        self.play_pause_btn = QPushButton("Воспроизвести")
        self.play_pause_btn.clicked.connect(self.toggle_play_pause)
        file_layout.addWidget(self.play_pause_btn)
        self.save_frame_btn = QPushButton("Сохранить кадр")
        self.save_frame_btn.clicked.connect(self.save_frame)
        file_layout.addWidget(self.save_frame_btn)
        self.suggest_thresh_btn = QPushButton("Подобрать пороги")
        self.suggest_thresh_btn.clicked.connect(self.suggest_thresholds)
        file_layout.addWidget(self.suggest_thresh_btn)

        self.tracking_cb = QCheckBox("Привязка разрезов к сосуду (трекинг)")
        self.tracking_cb.setChecked(False)
        self.tracking_cb.toggled.connect(self.toggle_tracking)
        file_layout.addWidget(self.tracking_cb)

        self.auto_perp_cb = QCheckBox("Автокоррекция разреза (перпендикуляр к границе)")
        self.auto_perp_cb.setChecked(False)
        self.auto_perp_cb.toggled.connect(self.toggle_auto_perp_cutline)
        file_layout.addWidget(self.auto_perp_cb)
        file_group.setLayout(file_layout)
        layout.addWidget(file_group)

        # --- Статистика градиентов ---
        self.gradient_group_box, self.show_gradient_group_cb, _, gradient_content, gradient_content_layout = self.make_groupbox_with_checkbox("Статистика градиентов", True)
        gradient_layout = QGridLayout()
        mode_layout = QHBoxLayout()
        self.manual_mode_radio = QRadioButton("Ручной режим")
        self.manual_mode_radio.setChecked(True)
        self.manual_mode_radio.toggled.connect(self.toggle_params_mode)
        self.auto_mode_radio = QRadioButton("Автоматический режим")
        self.auto_mode_radio.toggled.connect(self.toggle_params_mode)
        mode_layout.addWidget(self.manual_mode_radio)
        mode_layout.addWidget(self.auto_mode_radio)
        gradient_layout.addLayout(mode_layout, 0, 0, 1, 2)
        gradient_layout.addWidget(QLabel("Медиана:"), 1, 0)
        self.median_label = QLabel("---")
        gradient_layout.addWidget(self.median_label, 1, 1)
        gradient_layout.addWidget(QLabel("Стандартное отклонение:"), 2, 0)
        self.std_label = QLabel("---")
        gradient_layout.addWidget(self.std_label, 2, 1)
        gradient_content_layout.addLayout(gradient_layout)
        layout.addWidget(self.gradient_group_box)

        # --- Параметры границ ---
        self.edge_group_box, self.show_edge_group_cb, _, edge_content, edge_content_layout = self.make_groupbox_with_checkbox("Параметры отображения границ", True)
        edge_layout = QGridLayout()
        edge_layout.setHorizontalSpacing(8)
        edge_layout.setVerticalSpacing(6)
        edge_layout.addWidget(QLabel("Sigma:"), 0, 0)
        self.sigma_slider = QSlider(Qt.Horizontal)
        self.sigma_slider.setRange(10, 500)
        self.sigma_slider.setValue(100)
        self.sigma_slider.valueChanged.connect(self.update_sigma)
        edge_layout.addWidget(self.sigma_slider, 0, 1)
        self.sigma_edit = QLineEdit("1.00")
        self.sigma_edit.setFixedWidth(50)
        self.sigma_edit.returnPressed.connect(self.sigma_edit_changed)
        edge_layout.addWidget(self.sigma_edit, 0, 2)
        edge_layout.addWidget(QLabel("Нижний порог:"), 1, 0)
        self.low_thresh_slider = QSlider(Qt.Horizontal)
        self.low_thresh_slider.setRange(0, 2550)
        self.low_thresh_slider.setValue(90)
        self.low_thresh_slider.valueChanged.connect(self.update_low_thresh)
        edge_layout.addWidget(self.low_thresh_slider, 1, 1)
        self.low_thresh_edit = QLineEdit("9.0")
        self.low_thresh_edit.setFixedWidth(50)
        self.low_thresh_edit.returnPressed.connect(self.low_thresh_edit_changed)
        edge_layout.addWidget(self.low_thresh_edit, 1, 2)
        self.high_thresh_slider = QSlider(Qt.Horizontal)
        self.high_thresh_slider.setRange(0, 2550)
        self.high_thresh_slider.setValue(160)
        self.high_thresh_slider.valueChanged.connect(self.update_high_thresh)
        edge_layout.addWidget(QLabel("Верхний порог:"), 2, 0)
        edge_layout.addWidget(self.high_thresh_slider, 2, 1)
        self.high_thresh_edit = QLineEdit("16.0")
        self.high_thresh_edit.setFixedWidth(50)
        self.high_thresh_edit.returnPressed.connect(self.high_thresh_edit_changed)
        edge_layout.addWidget(self.high_thresh_edit, 2, 2)
        
        # --- Расширенные параметры фильтрации ---
        edge_layout.addWidget(QLabel("CLAHE Контраст:"), 3, 0)
        self.clahe_slider = QSlider(Qt.Horizontal)
        self.clahe_slider.setRange(10, 40)  # 1.0 до 4.0
        self.clahe_slider.setValue(20)  # 2.0
        self.clahe_slider.valueChanged.connect(self.update_clahe)
        edge_layout.addWidget(self.clahe_slider, 3, 1)
        self.clahe_edit = QLineEdit("2.0")
        self.clahe_edit.setFixedWidth(50)
        self.clahe_edit.returnPressed.connect(self.clahe_edit_changed)
        edge_layout.addWidget(self.clahe_edit, 3, 2)

        edge_layout.addWidget(QLabel("Бил. фильтр:"), 4, 0)
        self.bilateral_slider = QSlider(Qt.Horizontal)
        self.bilateral_slider.setRange(10, 100)
        self.bilateral_slider.setValue(30)
        self.bilateral_slider.valueChanged.connect(self.update_bilateral)
        edge_layout.addWidget(self.bilateral_slider, 4, 1)
        self.bilateral_edit = QLineEdit("30")
        self.bilateral_edit.setFixedWidth(50)
        self.bilateral_edit.returnPressed.connect(self.bilateral_edit_changed)
        edge_layout.addWidget(self.bilateral_edit, 4, 2)
        
        # Чекбокс снижения разрешения
        edge_layout.addWidget(QLabel("Снизить разрешение:"), 5, 0)
        self.reduce_resolution_cb = QCheckBox()
        self.reduce_resolution_cb.setChecked(False)
        self.reduce_resolution_cb.toggled.connect(self.toggle_reduce_resolution)
        edge_layout.addWidget(self.reduce_resolution_cb, 5, 1)
        
        edge_content_layout.addLayout(edge_layout)
        layout.addWidget(self.edge_group_box)
        
        # --- Преобразование Хафа ---
        self.hough_group_box, self.show_hough_group_cb, _, hough_content, hough_content_layout = self.make_groupbox_with_checkbox("Преобразование Хафа", True)
        hough_layout = QGridLayout()
        
        # Чекбокс включения/выключения Хафа
        hough_layout.addWidget(QLabel("Использовать Хаф:"), 0, 0)
        self.use_hough_cb = QCheckBox()
        self.use_hough_cb.setChecked(False)  # По умолчанию выключен
        self.use_hough_cb.toggled.connect(self.toggle_hough)
        hough_layout.addWidget(self.use_hough_cb, 0, 1)
        
        # Кривые линии
        hough_layout.addWidget(QLabel("Кривые линии:"), 0, 2)
        self.hough_curved_lines_cb = QCheckBox()
        self.hough_curved_lines_cb.setChecked(True)
        self.hough_curved_lines_cb.toggled.connect(self.toggle_hough_curved_lines)
        hough_layout.addWidget(self.hough_curved_lines_cb, 0, 3)
        
        # Порог детекции
        hough_layout.addWidget(QLabel("Порог:"), 1, 0)
        self.hough_thresh_slider = QSlider(Qt.Horizontal)
        self.hough_thresh_slider.setRange(1, 200)
        self.hough_thresh_slider.setValue(50)
        self.hough_thresh_slider.valueChanged.connect(self.update_hough_threshold)
        hough_layout.addWidget(self.hough_thresh_slider, 1, 1)
        self.hough_thresh_edit = QLineEdit("50")
        self.hough_thresh_edit.setFixedWidth(50)
        self.hough_thresh_edit.returnPressed.connect(self.hough_thresh_edit_changed)
        hough_layout.addWidget(self.hough_thresh_edit, 1, 2)
        
        # Мин. длина линии
        hough_layout.addWidget(QLabel("Мин. длина:"), 2, 0)
        self.hough_min_len_slider = QSlider(Qt.Horizontal)
        self.hough_min_len_slider.setRange(1, 100)
        self.hough_min_len_slider.setValue(30)
        self.hough_min_len_slider.valueChanged.connect(self.update_hough_min_length)
        hough_layout.addWidget(self.hough_min_len_slider, 2, 1)
        self.hough_min_len_edit = QLineEdit("30")
        self.hough_min_len_edit.setFixedWidth(50)
        self.hough_min_len_edit.returnPressed.connect(self.hough_min_len_edit_changed)
        hough_layout.addWidget(self.hough_min_len_edit, 2, 2)
        
        # Макс. разрыв
        hough_layout.addWidget(QLabel("Макс. разрыв:"), 3, 0)
        self.hough_max_gap_slider = QSlider(Qt.Horizontal)
        self.hough_max_gap_slider.setRange(1, 50)
        self.hough_max_gap_slider.setValue(10)
        self.hough_max_gap_slider.valueChanged.connect(self.update_hough_max_gap)
        hough_layout.addWidget(self.hough_max_gap_slider, 3, 1)
        self.hough_max_gap_edit = QLineEdit("10")
        self.hough_max_gap_edit.setFixedWidth(50)
        self.hough_max_gap_edit.returnPressed.connect(self.hough_max_gap_edit_changed)
        hough_layout.addWidget(self.hough_max_gap_edit, 3, 2)
        
        # Фильтр по углу
        hough_layout.addWidget(QLabel("Фильтр угла:"), 4, 0)
        self.hough_angle_filter_cb = QCheckBox()
        self.hough_angle_filter_cb.setChecked(False)
        self.hough_angle_filter_cb.toggled.connect(self.toggle_hough_angle_filter)
        hough_layout.addWidget(self.hough_angle_filter_cb, 4, 1)
        
        # Пороговый угол
        hough_layout.addWidget(QLabel("Порог угла:"), 5, 0)
        self.hough_angle_thresh_slider = QSlider(Qt.Horizontal)
        self.hough_angle_thresh_slider.setRange(0, 45)
        self.hough_angle_thresh_slider.setValue(30)
        self.hough_angle_thresh_slider.valueChanged.connect(self.update_hough_angle_threshold)
        hough_layout.addWidget(self.hough_angle_thresh_slider, 5, 1)
        self.hough_angle_thresh_edit = QLineEdit("30")
        self.hough_angle_thresh_edit.setFixedWidth(50)
        self.hough_angle_thresh_edit.returnPressed.connect(self.hough_angle_thresh_edit_changed)
        hough_layout.addWidget(self.hough_angle_thresh_edit, 5, 2)
        
        # Сглаживание контуров (только для кривых линий)
        hough_layout.addWidget(QLabel("Сглаживание:"), 6, 0)
        self.hough_contour_epsilon_slider = QSlider(Qt.Horizontal)
        self.hough_contour_epsilon_slider.setRange(5, 100)  # 0.5-10.0 в десятичных
        self.hough_contour_epsilon_slider.setValue(20)  # 2.0
        self.hough_contour_epsilon_slider.valueChanged.connect(self.update_hough_contour_epsilon)
        hough_layout.addWidget(self.hough_contour_epsilon_slider, 6, 1)
        self.hough_contour_epsilon_edit = QLineEdit("1.0")
        self.hough_contour_epsilon_edit.setFixedWidth(50)
        self.hough_contour_epsilon_edit.returnPressed.connect(self.hough_contour_epsilon_edit_changed)
        hough_layout.addWidget(self.hough_contour_epsilon_edit, 6, 2)
        
        hough_content_layout.addLayout(hough_layout)
        layout.addWidget(self.hough_group_box)

        # --- Масштаб ---
        self.zoom_group_box, self.show_zoom_group_cb, _, zoom_content, zoom_content_layout = self.make_groupbox_with_checkbox("Масштаб", True)
        zoom_layout = QGridLayout()
        zoom_layout.addWidget(QLabel("Масштаб:"), 0, 0)
        self.zoom_slider = QSlider(Qt.Horizontal)
        self.zoom_slider.setRange(100, 500)
        self.zoom_slider.setValue(100)
        self.zoom_slider.valueChanged.connect(self.update_zoom)
        zoom_layout.addWidget(self.zoom_slider, 0, 1)
        self.zoom_edit = QLineEdit("1.0")
        self.zoom_edit.setFixedWidth(50)
        self.zoom_edit.returnPressed.connect(self.zoom_edit_changed)
        zoom_layout.addWidget(self.zoom_edit, 0, 2)

        zoom_layout.addWidget(QLabel("мкм/пикс:"), 1, 0)
        self.um_per_px_edit = QLineEdit("1.0")
        self.um_per_px_edit.setFixedWidth(70)
        self.um_per_px_edit.setValidator(QDoubleValidator(0.000001, 1e9, 6))
        self.um_per_px_edit.returnPressed.connect(self.um_per_px_edit_changed)
        zoom_layout.addWidget(self.um_per_px_edit, 1, 1)

        self.reset_btn = QPushButton("Центрировать")
        self.reset_btn.clicked.connect(self.reset_pan)
        zoom_layout.addWidget(self.reset_btn, 2, 0, 1, 3)
        zoom_content_layout.addLayout(zoom_layout)
        layout.addWidget(self.zoom_group_box)

        layout.addStretch(1)
        
        # ДОБАВЬТЕ эту строку в самый конец __init__ метода:
        self.sync_controls()

    def make_groupbox_with_checkbox(self, title, checked=True):
        box = QGroupBox()
        header_layout = QHBoxLayout()
        cb = QCheckBox()
        cb.setChecked(checked)
        label = QLabel(title)
        header_layout.addWidget(cb)
        header_layout.addWidget(label)
        header_layout.addStretch(1)
        box.setLayout(QVBoxLayout())
        box.layout().addLayout(header_layout)
        content_widget = QWidget()
        content_layout = QVBoxLayout()
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_widget.setLayout(content_layout)
        box.layout().addWidget(content_widget)
        cb.stateChanged.connect(lambda state: content_widget.setVisible(state == Qt.Checked))
        content_widget.setVisible(cb.isChecked())
        return box, cb, label, content_widget, content_layout

    def sync_controls(self):
        # Синхронизировать значения контролов с состоянием VideoDisplayWidget
        v = self.video_display
        if v is None:
            return

        self.tracking_cb.blockSignals(True)
        self.tracking_cb.setChecked(bool(getattr(v, 'tracking_enabled', False)))
        self.tracking_cb.blockSignals(False)

        if hasattr(self, 'auto_perp_cb'):
            self.auto_perp_cb.blockSignals(True)
            self.auto_perp_cb.setChecked(bool(getattr(v, 'auto_perp_cutline_enabled', False)))
            self.auto_perp_cb.blockSignals(False)
            
        self.sigma_slider.blockSignals(True)
        self.sigma_slider.setValue(int(v.manager.edge_params['sigma'] * 100))
        self.sigma_slider.blockSignals(False)
        self.sigma_edit.setText(f"{v.manager.edge_params['sigma']:.2f}")

        self.low_thresh_slider.blockSignals(True)
        self.low_thresh_slider.setValue(int(v.manager.edge_params['low_thresh'] * 10))
        self.low_thresh_slider.blockSignals(False)
        self.low_thresh_edit.setText(f"{v.manager.edge_params['low_thresh']:.1f}")

        self.high_thresh_slider.blockSignals(True)
        self.high_thresh_slider.setValue(int(v.manager.edge_params['high_thresh'] * 10))
        self.high_thresh_slider.blockSignals(False)
        self.high_thresh_edit.setText(f"{v.manager.edge_params['high_thresh']:.1f}")

        self.zoom_slider.blockSignals(True)
        self.zoom_slider.setValue(int(v.manager.zoom_factor * 100))
        self.zoom_slider.blockSignals(False)
        self.zoom_edit.setText(f"{v.manager.zoom_factor:.1f}")

        self.manual_mode_radio.blockSignals(True)
        self.auto_mode_radio.blockSignals(True)
        self.manual_mode_radio.setChecked(not v.auto_params_mode)
        self.auto_mode_radio.setChecked(v.auto_params_mode)
        self.manual_mode_radio.blockSignals(False)
        self.auto_mode_radio.blockSignals(False)
        self.median_label.setText(f"Медиана: {v.gradient_median:.2f}" if v.gradient_median is not None else "Медиана: ---")
        self.std_label.setText(f"Ст. откл.: {v.gradient_std:.2f}" if v.gradient_std is not None else "Ст. откл.: ---")
        
        # Синхронизация новых параметров
        self.clahe_slider.blockSignals(True)
        self.clahe_slider.setValue(int(v.manager.clahe_clip_limit * 10))
        self.clahe_slider.blockSignals(False)
        self.clahe_edit.setText(f"{v.manager.clahe_clip_limit:.1f}")
        self.bilateral_slider.blockSignals(True)
        self.bilateral_slider.setValue(v.manager.bilateral_sigma)
        self.bilateral_slider.blockSignals(False)
        self.bilateral_edit.setText(f"{v.manager.bilateral_sigma}")
        
        # Синхронизация параметров Хафа
        self.use_hough_cb.blockSignals(True)
        self.use_hough_cb.setChecked(v.manager.use_hough)
        self.use_hough_cb.blockSignals(False)

        self.hough_curved_lines_cb.blockSignals(True)
        self.hough_curved_lines_cb.setChecked(v.manager.hough_use_curved_lines)
        self.hough_curved_lines_cb.blockSignals(False)

        self.hough_thresh_slider.blockSignals(True)
        self.hough_thresh_slider.setValue(v.manager.hough_threshold)
        self.hough_thresh_slider.blockSignals(False)
        self.hough_thresh_edit.setText(f"{v.manager.hough_threshold}")

        self.hough_min_len_slider.blockSignals(True)
        self.hough_min_len_slider.setValue(v.manager.hough_min_line_length)
        self.hough_min_len_slider.blockSignals(False)
        self.hough_min_len_edit.setText(f"{v.manager.hough_min_line_length}")

        self.hough_max_gap_slider.blockSignals(True)
        self.hough_max_gap_slider.setValue(v.manager.hough_max_line_gap)
        self.hough_max_gap_slider.blockSignals(False)
        self.hough_max_gap_edit.setText(f"{v.manager.hough_max_line_gap}")

        self.hough_angle_filter_cb.blockSignals(True)
        self.hough_angle_filter_cb.setChecked(v.manager.hough_use_angle_filter)
        self.hough_angle_filter_cb.blockSignals(False)

        self.hough_angle_thresh_slider.blockSignals(True)
        self.hough_angle_thresh_slider.setValue(v.manager.hough_angle_threshold)
        self.hough_angle_thresh_slider.blockSignals(False)
        self.hough_angle_thresh_edit.setText(f"{v.manager.hough_angle_threshold}")

        self.hough_contour_epsilon_slider.blockSignals(True)
        self.hough_contour_epsilon_slider.setValue(int(v.manager.hough_contour_approx_epsilon * 10))
        self.hough_contour_epsilon_slider.blockSignals(False)
        self.hough_contour_epsilon_edit.setText(f"{v.manager.hough_contour_approx_epsilon:.1f}")

        self.reduce_resolution_cb.blockSignals(True)
        self.reduce_resolution_cb.setChecked(v.manager.reduce_edge_resolution)
        self.reduce_resolution_cb.blockSignals(False)

        if hasattr(self, 'um_per_px_edit'):
            try:
                self.um_per_px_edit.setText(f"{float(getattr(v, 'um_per_px', 1.0)):.6g}")
            except Exception:
                self.um_per_px_edit.setText("1.0")

    def open_video(self):
        if self.video_display:
            self.video_display.open_video()
            self.play_pause_btn.setText("Воспроизвести")
            self.sync_controls()

    def open_image_sequence(self):
        if self.video_display:
            self.video_display.open_image_sequence()
            self.play_pause_btn.setText("Воспроизвести")
            self.sync_controls()

    def toggle_play_pause(self):
        if self.video_display:
            self.video_display.play_pause()
            self.play_pause_btn.setText("Пауза" if self.video_display.is_playing else "Воспроизвести")

    def toggle_tracking(self, checked):
        v = self.video_display
        if v is None:
            return
        v.tracking_enabled = checked
        if checked:
            if getattr(v, 'current_frame', None) is not None:
                try:
                    v._prev_gray_full_for_tracking = cv2.cvtColor(v.current_frame, cv2.COLOR_BGR2GRAY)
                except Exception:
                    v._prev_gray_full_for_tracking = None
                try:
                    for line_id, _ in list(v.user_lines.lines):
                        v.user_lines.init_track_for_line(line_id, v.current_frame)
                except Exception:
                    pass
        else:
            try:
                v._prev_gray_full_for_tracking = None
            except Exception:
                pass

    def toggle_auto_perp_cutline(self, checked):
        v = self.video_display
        if v is None:
            return
        v.auto_perp_cutline_enabled = checked
        v.redraw_current_frame()

    def save_frame(self):
        if self.video_display:
            self.video_display.save_frame()

    def suggest_thresholds(self):
        if self.video_display:
            low, high = self.video_display.suggest_thresholds()
            if low is not None and high is not None:
                self.low_thresh_slider.setValue(int(low * 10))
                self.low_thresh_edit.setText(f"{low:.1f}")
                self.high_thresh_slider.setValue(int(high * 10))
                self.high_thresh_edit.setText(f"{high:.1f}")

    def update_sigma(self, value):
        sigma = value / 100.0
        if self.video_display:
            self.video_display.set_sigma(sigma)
            self.sigma_edit.setText(f"{sigma:.2f}")
            self.sync_controls()

    def sigma_edit_changed(self):
        try:
            value = float(self.sigma_edit.text())
            if 0.1 <= value <= 5.0 and self.video_display:
                self.video_display.set_sigma(value)
                self.sigma_slider.setValue(int(value * 100))
                self.sync_controls()
            else:
                if self.video_display:
                    self.sigma_edit.setText(f"{self.video_display.manager.edge_params['sigma']:.2f}")
        except ValueError:
            if self.video_display:
                self.sigma_edit.setText(f"{self.video_display.manager.edge_params['sigma']:.2f}")

    def update_low_thresh(self, value):
        thresh = value / 10.0
        if self.video_display:
            if thresh > self.video_display.manager.edge_params['high_thresh']:
                thresh = self.video_display.manager.edge_params['high_thresh']
                self.low_thresh_slider.setValue(int(thresh * 10))
            self.video_display.set_low_thresh(thresh)
            self.low_thresh_edit.setText(f"{thresh:.1f}")
            self.sync_controls()

    def low_thresh_edit_changed(self):
        try:
            value = float(self.low_thresh_edit.text())
            if 0 <= value <= 255 and self.video_display:
                if value > self.video_display.manager.edge_params['high_thresh']:
                    value = self.video_display.manager.edge_params['high_thresh']
                self.video_display.set_low_thresh(value)
                self.low_thresh_slider.setValue(int(value * 10))
                self.low_thresh_edit.setText(f"{value:.1f}")
                self.sync_controls()
            else:
                if self.video_display:
                    self.low_thresh_edit.setText(f"{self.video_display.manager.edge_params['low_thresh']:.1f}")
        except ValueError:
            if self.video_display:
                self.low_thresh_edit.setText(f"{self.video_display.manager.edge_params['low_thresh']:.1f}")

    def update_high_thresh(self, value):
        thresh = value / 10.0
        if self.video_display:
            if thresh < self.video_display.manager.edge_params['low_thresh']:
                thresh = self.video_display.manager.edge_params['low_thresh']
                self.high_thresh_slider.setValue(int(thresh * 10))
            self.video_display.set_high_thresh(thresh)
            self.high_thresh_edit.setText(f"{thresh:.1f}")
            self.sync_controls()

    def high_thresh_edit_changed(self):
        try:
            value = float(self.high_thresh_edit.text())
            if 0 <= value <= 255 and self.video_display:
                if value < self.video_display.manager.edge_params['low_thresh']:
                    value = self.video_display.manager.edge_params['low_thresh']
                self.video_display.set_high_thresh(value)
                self.high_thresh_slider.setValue(int(value * 10))
                self.high_thresh_edit.setText(f"{value:.1f}")
                self.sync_controls()
            else:
                if self.video_display:
                    self.high_thresh_edit.setText(f"{self.video_display.manager.edge_params['high_thresh']:.1f}")
        except ValueError:
            if self.video_display:
                self.high_thresh_edit.setText(f"{self.video_display.manager.edge_params['high_thresh']:.1f}")

    def update_zoom(self, value):
        zoom = value / 100.0
        if self.video_display:
            self.video_display.set_zoom(zoom)
            self.zoom_edit.setText(f"{zoom:.1f}")
            self.sync_controls()

    def zoom_edit_changed(self):
        try:
            value = float(self.zoom_edit.text())
            if 1.0 <= value <= 5.0 and self.video_display:
                self.video_display.set_zoom(value)
                self.zoom_slider.setValue(int(value * 100))
                self.sync_controls()
            else:
                if self.video_display:
                    self.zoom_edit.setText(f"{self.video_display.manager.zoom_factor:.1f}")
        except ValueError:
            if self.video_display:
                self.zoom_edit.setText(f"{self.video_display.manager.zoom_factor:.1f}")

    def um_per_px_edit_changed(self):
        if not self.video_display:
            return
        try:
            value = float(self.um_per_px_edit.text())
        except ValueError:
            self.um_per_px_edit.setText(f"{float(getattr(self.video_display, 'um_per_px', 1.0)):.6g}")
            return
        if value <= 0:
            self.um_per_px_edit.setText(f"{float(getattr(self.video_display, 'um_per_px', 1.0)):.6g}")
            return
        self.video_display.set_um_per_px(value)

    def reset_pan(self):
        if self.video_display:
            self.video_display.reset_pan()
            self.sync_controls()

    def toggle_params_mode(self):
        auto = self.auto_mode_radio.isChecked()
        if self.video_display:
            self.video_display.set_auto_params_mode(auto)
            # Включаем/отключаем контролы в зависимости от режима
            for w in [self.sigma_slider, self.sigma_edit, self.low_thresh_slider, 
                     self.low_thresh_edit, self.high_thresh_slider, self.high_thresh_edit, 
                     self.suggest_thresh_btn, self.clahe_slider, self.clahe_edit, 
                     self.bilateral_slider, self.bilateral_edit]:
                w.setEnabled(not auto)
            self.sync_controls()


    # Новые методы для расширенных параметров
    def update_clahe(self, value):
        clahe_value = value / 10.0
        if self.video_display:
            self.video_display.manager.clahe_clip_limit = clahe_value
            self.clahe_edit.setText(f"{clahe_value:.1f}")
            self.video_display.redraw_current_frame()

    def clahe_edit_changed(self):
        try:
            value = float(self.clahe_edit.text())
            if 1.0 <= value <= 4.0 and self.video_display:
                self.video_display.manager.clahe_clip_limit = value
                self.clahe_slider.setValue(int(value * 10))
                self.video_display.redraw_current_frame()
            else:
                if self.video_display:
                    self.clahe_edit.setText(f"{self.video_display.manager.clahe_clip_limit:.1f}")
        except ValueError:
            if self.video_display:
                self.clahe_edit.setText(f"{self.video_display.manager.clahe_clip_limit:.1f}")

    def update_bilateral(self, value):
        if self.video_display:
            self.video_display.manager.bilateral_sigma = value
            self.bilateral_edit.setText(f"{value}")
            self.video_display.redraw_current_frame()

    def bilateral_edit_changed(self):
        try:
            value = int(self.bilateral_edit.text())
            if 10 <= value <= 100 and self.video_display:
                self.video_display.manager.bilateral_sigma = value
                self.bilateral_slider.setValue(value)
                self.video_display.redraw_current_frame()
            else:
                if self.video_display:
                    self.bilateral_edit.setText(f"{self.video_display.manager.bilateral_sigma}")
        except ValueError:
            if self.video_display:
                self.bilateral_edit.setText(f"{self.video_display.manager.bilateral_sigma}")
    
    def toggle_reduce_resolution(self, checked):
        if self.video_display:
            self.video_display.manager.reduce_edge_resolution = checked
            # Очищаем кеш при изменении разрешения
            self.video_display._cache['cache_key'] = None
            self.video_display.redraw_current_frame()
    
    def toggle_hough(self, checked):
        if self.video_display:
            self.video_display.manager.use_hough = checked
            # Если отключаем Хаф, автоматически отключаем и кривые линии
            if not checked:
                self.video_display.manager.hough_use_curved_lines = False
                self.hough_curved_lines_cb.setChecked(False)
            # Очищаем кеш при изменении параметра Хафа
            self.video_display._cache['cache_key'] = None
            self.video_display.redraw_current_frame()
    
    def toggle_hough_curved_lines(self, checked):
        if self.video_display:
            self.video_display.manager.hough_use_curved_lines = checked
            self.video_display.redraw_current_frame()
    
    def update_hough_threshold(self, value):
        if self.video_display:
            self.video_display.manager.hough_threshold = value
            self.hough_thresh_edit.setText(f"{value}")
            self.video_display.redraw_current_frame()
    
    def hough_thresh_edit_changed(self):
        try:
            value = int(self.hough_thresh_edit.text())
            if 1 <= value <= 200 and self.video_display:
                self.video_display.manager.hough_threshold = value
                self.hough_thresh_slider.setValue(value)
                self.video_display.redraw_current_frame()
            else:
                if self.video_display:
                    self.hough_thresh_edit.setText(f"{self.video_display.manager.hough_threshold}")
        except ValueError:
            if self.video_display:
                self.hough_thresh_edit.setText(f"{self.video_display.manager.hough_threshold}")
    
    def update_hough_min_length(self, value):
        if self.video_display:
            self.video_display.manager.hough_min_line_length = value
            self.hough_min_len_edit.setText(f"{value}")
            self.video_display.redraw_current_frame()
    
    def hough_min_len_edit_changed(self):
        try:
            value = int(self.hough_min_len_edit.text())
            if 1 <= value <= 100 and self.video_display:
                self.video_display.manager.hough_min_line_length = value
                self.hough_min_len_slider.setValue(value)
                self.video_display.redraw_current_frame()
            else:
                if self.video_display:
                    self.hough_min_len_edit.setText(f"{self.video_display.manager.hough_min_line_length}")
        except ValueError:
            if self.video_display:
                self.hough_min_len_edit.setText(f"{self.video_display.manager.hough_min_line_length}")
    
    def update_hough_max_gap(self, value):
        if self.video_display:
            self.video_display.manager.hough_max_line_gap = value
            self.hough_max_gap_edit.setText(f"{value}")
            self.video_display.redraw_current_frame()
    
    def hough_max_gap_edit_changed(self):
        try:
            value = int(self.hough_max_gap_edit.text())
            if 1 <= value <= 50 and self.video_display:
                self.video_display.manager.hough_max_line_gap = value
                self.hough_max_gap_slider.setValue(value)
                self.video_display.redraw_current_frame()
            else:
                if self.video_display:
                    self.hough_max_gap_edit.setText(f"{self.video_display.manager.hough_max_line_gap}")
        except ValueError:
            if self.video_display:
                self.hough_max_gap_edit.setText(f"{self.video_display.manager.hough_max_line_gap}")
    
    def toggle_hough_angle_filter(self, checked):
        if self.video_display:
            self.video_display.manager.hough_use_angle_filter = checked
            self.video_display.redraw_current_frame()
    
    def update_hough_angle_threshold(self, value):
        if self.video_display:
            self.video_display.manager.hough_angle_threshold = value
            self.hough_angle_thresh_edit.setText(f"{value}")
            self.video_display.redraw_current_frame()
    
    def hough_angle_thresh_edit_changed(self):
        try:
            value = int(self.hough_angle_thresh_edit.text())
            if 0 <= value <= 45 and self.video_display:
                self.video_display.manager.hough_angle_threshold = value
                self.hough_angle_thresh_slider.setValue(value)
                self.video_display.redraw_current_frame()
            else:
                if self.video_display:
                    self.hough_angle_thresh_edit.setText(f"{self.video_display.manager.hough_angle_threshold}")
        except ValueError:
            if self.video_display:
                self.hough_angle_thresh_edit.setText(f"{self.video_display.manager.hough_angle_threshold}")
    
    def update_hough_contour_epsilon(self, value):
        epsilon_value = value / 10.0
        if self.video_display:
            self.video_display.manager.hough_contour_approx_epsilon = epsilon_value
            self.hough_contour_epsilon_edit.setText(f"{epsilon_value:.1f}")
            self.video_display.redraw_current_frame()
    
    def hough_contour_epsilon_edit_changed(self):
        try:
            value = float(self.hough_contour_epsilon_edit.text())
            if 0.1 <= value <= 5.0 and self.video_display:
                self.video_display.manager.hough_contour_approx_epsilon = value
                self.hough_contour_epsilon_slider.setValue(int(value * 10))
                self.video_display.redraw_current_frame()
            else:
                if self.video_display:
                    self.hough_contour_epsilon_edit.setText(f"{self.video_display.manager.hough_contour_approx_epsilon:.1f}")
        except ValueError:
            if self.video_display:
                self.hough_contour_epsilon_edit.setText(f"{self.video_display.manager.hough_contour_approx_epsilon:.1f}")

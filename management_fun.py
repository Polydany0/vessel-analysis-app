import cv2
import os
from datetime import datetime
import numpy as np

class VideoManager:
    def __init__(self):
        self.paused = False
        self.edge_params = {
            'sigma': 1.0,
            'low_thresh': 16,
            'high_thresh': 29
        }
        self.sigma_step = 0.01
        
        # Новые параметры для расширенной фильтрации
        self.clahe_clip_limit = 2.0    # Контраст CLAHE (1.0-4.0)
        self.bilateral_sigma = 30       # Сила билатерального фильтра (10-100)
        
        # Параметр снижения разрешения маски границ
        self.reduce_edge_resolution = False  # Снижать разрешение маски границ в 2 раза (ускорение + снижение шума)
        
        # Параметры преобразования Хафа
        self.use_hough = False          # Использовать преобразование Хафа
        self.hough_use_curved_lines = True  # Использовать кривые линии (через контуры) вместо прямых
        self.hough_threshold = 50       # Порог для детекции линий (10-200, меньше = больше линий)
        self.hough_min_line_length = 30 # Минимальная длина линии (10-100 пикселей)
        self.hough_max_line_gap = 10    # Максимальный разрыв между точками (5-50 пикселей)
        self.hough_angle_threshold = 30 # Пороговый угол для фильтрации (0-45 градусов)
        self.hough_use_angle_filter = False  # Фильтровать линии по углу
        self.hough_contour_approx_epsilon = 1.0  # Параметр сглаживания контуров (0.1-5.0 в процентах)
        
        # Параметры масштабирования и перемещения
        self.zoom_factor = 1.0
        self.zoom_step = 0.1
        self.pan_x = 0.5  # Центр видео по горизонтали (0.0 - 1.0)
        self.pan_y = 0.5  # Центр видео по вертикали (0.0 - 1.0)
        self.is_panning = False
        self.last_mouse_pos = None
        self.viewport_width = 800   # Размер окна просмотра
        self.viewport_height = 600  # (соотношение 4:3)

    def toggle_pause(self):
        """Пауза/продолжение воспроизведения"""
        self.paused = not self.paused

    def save_current_frame(self, frame):
        """Сохранение текущего кадра"""
        if not os.path.exists("saved_frames"):
            os.makedirs("saved_frames")
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"saved_frames/frame_{timestamp}.jpg"
        cv2.imwrite(filename, frame)
        print(f"\nКадр сохранен: {filename}")

    def adjust_edge_params(self, key):
        """Изменение параметров детекции краев"""
        if key == ord('1'):  # Уменьшение sigma
            self.edge_params['sigma'] = max(0.1, self.edge_params['sigma'] - self.sigma_step)
        elif key == ord('2'):  # Увеличение sigma
            self.edge_params['sigma'] = min(5.0, self.edge_params['sigma'] + self.sigma_step)
        elif key == ord('3'):  # Уменьшение нижнего порога
            self.edge_params['low_thresh'] = max(0, self.edge_params['low_thresh'] - 1)
        elif key == ord('4'):  # Увеличение нижнего порога
            self.edge_params['low_thresh'] = min(255, self.edge_params['low_thresh'] + 1)
        elif key == ord('5'):  # Уменьшение верхнего порога
            self.edge_params['high_thresh'] = max(0, self.edge_params['high_thresh'] - 1)
        elif key == ord('6'):  # Увеличение верхнего порога
            self.edge_params['high_thresh'] = min(255, self.edge_params['high_thresh'] + 1)

    def handle_mouse(self, event, x, y, flags, param):
        """Обработка событий мыши"""
        if event == cv2.EVENT_MOUSEWHEEL:
            # Масштабирование колесиком мыши
            old_zoom = self.zoom_factor
            
            if flags > 0:  # Увеличение
                self.zoom_factor = min(5.0, self.zoom_factor + self.zoom_step)
            else:  # Уменьшение
                self.zoom_factor = max(0.1, self.zoom_factor - self.zoom_step)
                
            # Корректируем положение, чтобы точка под курсором оставалась на месте
            if param is not None and len(param.shape) >= 2:
                viewport_w, viewport_h = self.viewport_width, self.viewport_height
                
                # Относительное положение курсора в окне
                rel_x = x / viewport_w
                rel_y = y / viewport_h
                
                # Смещение от центра (от -0.5 до 0.5)
                dx = rel_x - 0.5
                dy = rel_y - 0.5
                
                # Корректируем смещение, чтобы курсор оставался над той же точкой изображения
                zoom_change = self.zoom_factor / old_zoom
                self.pan_x += dx * (1 - 1/zoom_change) / self.zoom_factor
                self.pan_y += dy * (1 - 1/zoom_change) / self.zoom_factor
                
                # Ограничиваем перемещение
                self.pan_x = max(0, min(1, self.pan_x))
                self.pan_y = max(0, min(1, self.pan_y))
                
        elif event == cv2.EVENT_RBUTTONDOWN:
            # Начало перемещения
            self.is_panning = True
            self.last_mouse_pos = (x, y)
            
        elif event == cv2.EVENT_MOUSEMOVE and self.is_panning:
            # Перемещение с зажатой правой кнопкой
            if self.last_mouse_pos and param is not None and len(param.shape) >= 2:
                dx = (x - self.last_mouse_pos[0]) / self.viewport_width
                dy = (y - self.last_mouse_pos[1]) / self.viewport_height
                
                # Учитываем масштаб при перемещении (чем больше масштаб, тем меньше сдвиг)
                self.pan_x -= dx / self.zoom_factor
                self.pan_y -= dy / self.zoom_factor
                
                # Ограничиваем перемещение
                self.pan_x = max(0, min(1, self.pan_x))
                self.pan_y = max(0, min(1, self.pan_y))
                
                self.last_mouse_pos = (x, y)
                
        elif event == cv2.EVENT_RBUTTONUP:
            # Конец перемещения
            self.is_panning = False
            self.last_mouse_pos = None

    def apply_zoom_and_pan(self, frame):
        # Применение масштабирования и перемещения к кадру
        # Сохраняем исходное изображение для обработки событий мыши
        # Получаем размеры исходного кадра
        height, width = frame.shape[:2]
        
        # Вычисляем размер области просмотра в пространстве исходного изображения
        view_width = width / self.zoom_factor
        view_height = view_width / (4/3)  # Соотношение 4:3
        
        # Если высота области просмотра больше высоты изображения,
        # пересчитываем ширину для сохранения соотношения
        if view_height > height:
            view_height = height
            view_width = view_height * (4/3)
        
        # Вычисляем координаты центра области просмотра
        center_x = int(self.pan_x * width)
        center_y = int(self.pan_y * height)
        
        # Вычисляем координаты верхнего левого угла области просмотра
        x1 = int(center_x - view_width / 2)
        y1 = int(center_y - view_height / 2)
        
        # Проверяем границы
        x1 = max(0, min(x1, width - int(view_width)))
        y1 = max(0, min(y1, height - int(view_height)))
        
        # Вычисляем координаты нижнего правого угла
        x2 = int(x1 + view_width)
        y2 = int(y1 + view_height)
        
        # Проверяем границы еще раз
        x2 = min(width, x2)
        y2 = min(height, y2)
        
        # Вырезаем область просмотра
        view_frame = frame[y1:y2, x1:x2]
        
        # Масштабируем область просмотра до размера 4:3
        display_width = self.viewport_width
        display_height = self.viewport_height
        display_frame = cv2.resize(view_frame, (display_width, display_height))
        
        # Для отладки, нарисуем рамку и информацию о масштабе
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.rectangle(display_frame, (0, 0), (display_width-1, display_height-1), (0, 0, 255), 2)
        cv2.putText(display_frame, f"Zoom: {self.zoom_factor:.1f}x", 
                    (10, display_height-10), font, 0.5, (0, 0, 255), 1)
        return display_frame

    def draw_params_overlay(self, frame):
        """Отрисовка параметров на кадре"""
        height, width = frame.shape[:2]
        # Создаем полупрозрачный фон для текста
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (300, 120), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)
        
        # Текст параметров
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 2
        color = (0, 255, 0)
        
        y_pos = 40
        cv2.putText(frame, f"Sigma: {self.edge_params['sigma']:.2f}", (20, y_pos), font, font_scale, color, thickness)
        y_pos += 30
        cv2.putText(frame, f"Low threshold: {self.edge_params['low_thresh']}", (20, y_pos), font, font_scale, color, thickness)
        y_pos += 30
        cv2.putText(frame, f"High threshold: {self.edge_params['high_thresh']}", (20, y_pos), font, font_scale, color, thickness)
        
        return frame

    def print_controls(self):
        """Вывод инструкций по управлению"""
        print("\n=== Управление ===")
        print("Пробел - пауза/продолжение")
        print("S - сохранение текущего кадра")
        print("Q - выход")
        print("\nНастройка параметров детекции:")
        print("1 - уменьшить sigma")
        print("2 - увеличить sigma")
        print("3 - уменьшить нижний порог")
        print("4 - увеличить нижний порог")
        print("5 - уменьшить верхний порог")
        print("6 - увеличить верхний порог")
        print("\nУправление видео:")
        print("Колесико мыши - масштабирование")
        print("Правая кнопка мыши + перетаскивание - перемещение")

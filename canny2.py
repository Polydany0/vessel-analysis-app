import time
import cv2
import numpy as np


def reduce_mask_resolution(edges_mask, factor=2):
    """
    Снижает разрешение бинарной маски границ путем downsampling.
    Оптимизированная версия с использованием cv2.resize для лучшей производительности.
    
    Args:
        edges_mask: Бинарная маска границ (uint8, 0/255)
        factor: Коэффициент снижения разрешения (2 = каждые 2x2 пикселя -> 1 пиксель)
    
    Returns:
        Уменьшенная бинарная маска границ
    """
    if edges_mask is None or edges_mask.size == 0:
        return edges_mask
    
    h, w = edges_mask.shape
    
    # Вычисляем новые размеры
    new_w = w // factor
    new_h = h // factor
    
    if new_h < 1 or new_w < 1:
        return edges_mask
    
    # Используем cv2.resize с INTER_AREA для эффективного downsampling
    # INTER_AREA лучше всего подходит для уменьшения изображений и работает быстро
    # После уменьшения порогуем результат для получения бинарной маски
    reduced = cv2.resize(edges_mask, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    # Порогуем: если значение > 127 (примерно 50% от 255), то результат 255
    # Это эквивалентно "если хотя бы 1 из 4 пикселей активен"
    result = (reduced > 127).astype(np.uint8) * 255
    
    return result

def canny_enhanced_detection(img, sigma=2.0, low_thresh=16, high_thresh=29, 
                           clahe_clip_limit=2.0, bilateral_sigma=10):
    
    """
    Улучшенный детектор границ с контролем всех параметров фильтрации
    """
    
    t0 = time.perf_counter()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 1. Гауссово размытие для подавления шума
    blur_sigma = max(0.1, sigma)
    ksize = int(2 * np.ceil(2 * blur_sigma) + 1)
    strongly_blurred = cv2.GaussianBlur(gray, (ksize, ksize), sigmaX=blur_sigma * 2.0)
    
    # 1.5 Медианное

    # 2. CLAHE с контролируемым параметром clipLimit
    clahe = cv2.createCLAHE(clipLimit=clahe_clip_limit, tileGridSize=(8, 8))
    contrasted = clahe.apply(strongly_blurred)
    
    # 3. Билатеральная фильтрация с контролируемой силой
    bilateral = cv2.bilateralFilter(contrasted, d=15, sigmaColor=bilateral_sigma, sigmaSpace=bilateral_sigma)
    
    # 4. Морфологическое закрытие ДО Canny для соединения близких градиентов
    kernel_pre = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    morph_closed = cv2.morphologyEx(bilateral, cv2.MORPH_CLOSE, kernel_pre)
    
    # 5. Canny с заданными порогами
    canny = cv2.Canny(morph_closed, threshold1=low_thresh, threshold2=high_thresh)
    
    # 6. Морфологическое закрытие ПОСЛЕ Canny для соединения разрывов в границах
    kernel_post = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    final_edges = cv2.morphologyEx(canny, cv2.MORPH_CLOSE, kernel_post)
    
    t1 = time.perf_counter()
    print(f'[CANNY_PROFILE] enhanced | total: {int((t1-t0)*1000)} ms')
    return final_edges


def apply_hough_lines(edges_mask, threshold=50, min_line_length=30, max_line_gap=10, 
                     angle_threshold=30, use_angle_filter=True, use_curved_lines=True,
                     contour_approx_epsilon=2.0, return_components=False):
    """
    Применяет преобразование Хафа к бинарной маске границ для соединения обрывистых линий.
    Поддерживает как прямые линии (классический Хаф), так и кривые линии (через контуры).
    
    Args:
        edges_mask: Бинарная маска границ (uint8, 0/255)
        threshold: Минимальное количество пересечений для детекции линии (меньше = больше линий)
        min_line_length: Минимальная длина линии в пикселях
        max_line_gap: Максимальный разрыв между точками линии для их соединения
        angle_threshold: Пороговый угол в градусах для фильтрации (0 = только вертикальные, 90 = все)
        use_angle_filter: Если True, фильтрует линии по углу (сосуды обычно вертикальные)
        use_curved_lines: Если True, использует контуры для кривых линий, иначе прямые линии Хафа
        contour_approx_epsilon: Параметр аппроксимации контуров (меньше = точнее, больше = сглаженнее)
    
    Returns:
        Бинарная маска с нарисованными линиями (прямыми или кривыми)
    """
    if edges_mask is None or edges_mask.size == 0:
        return edges_mask
    
    h, w = edges_mask.shape
    base_mask = (edges_mask > 0).astype(np.uint8) * 255
    hough_mask = np.zeros_like(base_mask)
    
    if use_curved_lines:
        # Метод кривых линий через контуры
        # Находим контуры из границ (RETR_LIST для всех контуров, не только внешних)
        # Используем CHAIN_APPROX_SIMPLE для более компактного представления
        contours, _ = cv2.findContours(edges_mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        
        # Если есть разрывы (max_line_gap > 0), расширяем контуры для соединения близких точек
        if max_line_gap > 0:
            # Создаем морфологическую структуру для расширения
            kernel_size = max(3, int(max_line_gap / 2))
            if kernel_size % 2 == 0:
                kernel_size += 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
            connected = cv2.morphologyEx(edges_mask, cv2.MORPH_CLOSE, kernel)
            contours, _ = cv2.findContours(connected, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        
        # Порог (threshold) используем для фильтрации контуров по количеству точек
        # Чем больше threshold, тем меньше контуров останется (более значимые)
        min_contour_points = max(3, threshold // 10)  # Примерно threshold/10 точек минимум
        
        for contour in contours:
            # Фильтруем слишком короткие контуры по реальной длине в пикселях
            contour_length = cv2.arcLength(contour, False)
            if contour_length < min_line_length:
                continue
            
            # Фильтруем по количеству точек (параметр threshold)
            if len(contour) < min_contour_points:
                continue
            
            # Аппроксимируем контур для сглаживания
            # epsilon - максимальное расстояние от исходного контура до аппроксимированного
            # Используем процент от длины контура для более точного контроля
            epsilon = (contour_approx_epsilon / 100.0) * contour_length
            # Минимальный epsilon для предотвращения слишком грубой аппроксимации
            epsilon = max(0.5, epsilon)
            approx = cv2.approxPolyDP(contour, epsilon, False)
            
            # Если после аппроксимации осталось слишком мало точек, пропускаем
            if len(approx) < 2:
                continue
            
            if use_angle_filter and len(contour) >= 2:
                try:
                    vx, vy, _, _ = cv2.fitLine(contour, cv2.DIST_L2, 0, 0.01, 0.01)
                    vx = float(vx)
                    vy = float(vy)
                    angle = np.abs(np.arctan2(vy, vx) * 180 / np.pi)
                    if angle > 90:
                        angle = 180 - angle
                    if angle < (90 - angle_threshold):
                        continue
                except Exception:
                    pass
            
            # Рисуем сглаженный контур как кривую линию
            # Преобразуем в формат для polylines и рисуем плавную линию
            pts = approx.reshape(-1, 1, 2).astype(np.int32)
            # Используем все точки для более плавной кривой
            cv2.polylines(hough_mask, [pts], False, 255, 1, lineType=cv2.LINE_AA)
    else:
        # Классический метод прямых линий через Probabilistic Hough Line Transform
        lines = cv2.HoughLinesP(
            edges_mask,
            rho=1,                    # Разрешение расстояния (1 пиксель)
            theta=np.pi/180,          # Разрешение угла (1 градус)
            threshold=threshold,      # Минимальное количество пересечений
            minLineLength=min_line_length,
            maxLineGap=max_line_gap
        )
        
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                
                # Фильтрация по углу (для сосудов, которые обычно вертикальные)
                if use_angle_filter:
                    # Вычисляем угол линии
                    dx = x2 - x1
                    dy = y2 - y1
                    if dx != 0:
                        angle = np.abs(np.arctan2(dy, dx) * 180 / np.pi)
                        # Нормализуем угол от 0 до 90 градусов
                        if angle > 90:
                            angle = 180 - angle
                        
                        # Фильтруем: оставляем линии близкие к вертикали (0-30°) или горизонтали (60-90°)
                        if angle > angle_threshold and angle < (90 - angle_threshold):
                            continue  # Пропускаем диагональные линии
                
                # Рисуем линию на маске
                cv2.line(hough_mask, (x1, y1), (x2, y2), 255, 1)

    # Важно: возвращаем ОБЪЕДИНЕНИЕ исходных границ и линий/контуров Хафа.
    # Если вернуть только hough_mask, то реальные границы могут быть потеряны,
    # и разрезы будут «не находить» пересечения (ширина уйдет в max_dist).
    union_mask = cv2.bitwise_or(base_mask, hough_mask)
    if return_components:
        return union_mask, hough_mask, base_mask
    return union_mask
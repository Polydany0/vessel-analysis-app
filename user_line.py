# user_line.py
# Модуль для управления пользовательскими линиями, измерения ширины сосудов и их визуализации.
# Используется для взаимодействия пользователя с изображением (добавление, удаление, измерение линий).
import numpy as np
import cv2

class TrackState:
    def __init__(self):
        self.enabled = False
        self.lost_count = 0
        self.bbox_half_size = 30
        self.prev_pts = None
        self.last_center = None
        self.max_move_px = 30
        self.min_pts = 6

class UserLineManager:
    def __init__(self):
        # Список линий: каждая линия это (line_id, (pt1, pt2))
        # line_id - уникальный идентификатор разреза в рамках сессии
        self.lines = []  # Список кортежей: (line_id, ((x1, y1), (x2, y2)))
        self.temp_start = None  # Временная точка старта линии
        self.next_line_id = 1  # Счетчик для генерации уникальных ID
        self.tracks = {}
        self.auto_perp_state = {}
        self.auto_perp_roi_half = 40        # fallback если длина линии неизвестна
        self.auto_perp_min_edge_pts = 15
        self.auto_perp_max_angle_deg = 5    # max поворот за 1 кадр
        self.auto_perp_smooth_alpha = 0.9625  # ~4x медленнее сходимость (~3.75% за кадр)
        self.auto_perp_angle_buf_size = 7   # буфер последних оценок
        self.auto_perp_len_update_interval = 30  # пересчёт ROI по длине раз в N кадров
        self.auto_perp_max_total_deg = 45   # max отклонение от начального угла за всё время

    def start_line(self, pt):
        self.temp_start = pt

    def finish_line(self, pt):
        if self.temp_start is not None:
            line_id = self.next_line_id
            self.next_line_id += 1
            self.lines.append((line_id, (self.temp_start, pt)))
            self.temp_start = None
            return line_id
        return None

    def clear(self):
        self.lines = []
        self.temp_start = None
        self.next_line_id = 1
        self.tracks = {}
        self.auto_perp_state = {}

    def draw_lines(self, frame, zoom_params, cross_points=None, line_ids_map=None):
        '''
        frame: изображение для отображения (после apply_zoom_and_pan)
        zoom_params: dict с ключами:
            - x1, y1: левый верхний угол области просмотра в исходных координатах
            - view_width, view_height: размеры области просмотра в исходных координатах
            - display_width, display_height: размеры отображаемого окна (обычно 800x600)
        line_ids_map: словарь {line_id: номер_для_отображения} для отображения номеров разрезов
        '''
        x1, y1 = zoom_params['x1'], zoom_params['y1']
        view_width, view_height = zoom_params['view_width'], zoom_params['view_height']
        disp_w, disp_h = zoom_params['display_width'], zoom_params['display_height']

        for idx, (line_id, (pt1, pt2)) in enumerate(self.lines):
            # Переводим координаты из исходного изображения в координаты отображения
            sx = int((pt1[0] - x1) / view_width * disp_w)
            sy = int((pt1[1] - y1) / view_height * disp_h)
            ex = int((pt2[0] - x1) / view_width * disp_w)
            ey = int((pt2[1] - y1) / view_height * disp_h)
            cv2.line(frame, (sx, sy), (ex, ey), (0, 140, 255), 1)  # Оранжевый BGR
            # Центр линии
            cx = int((sx + ex) / 2)
            cy = int((sy + ey) / 2)
            cv2.circle(frame, (cx, cy), 3, (0, 140, 255), -1)
            # Визуализация точек пересечения
            if cross_points is not None and idx < len(cross_points):
                for cross in cross_points[idx]:
                    if cross is not None:
                        cv2.circle(frame, cross, 2, (255, 0, 0), -1)  # синий кружок
        return frame 

    def remove_nearest_line(self, pt, max_dist=20):
        '''
        Удаляет ближайшую к pt ((x, y) в координатах исходного кадра) линию, если расстояние до нее < max_dist (в пикселях исходного кадра)
        Возвращает line_id удаленной линии или None
        '''
        if not self.lines:
            return None
        min_dist = float('inf')
        min_idx = -1
        for i, (line_id, (p1, p2)) in enumerate(self.lines):
            dist = self._point_to_segment_dist(pt, p1, p2)
            if dist < min_dist:
                min_dist = dist
                min_idx = i
        if min_dist <= max_dist:
            removed_line_id = self.lines[min_idx][0]
            self.lines.pop(min_idx)
            if removed_line_id in self.tracks:
                del self.tracks[removed_line_id]
            if removed_line_id in self.auto_perp_state:
                del self.auto_perp_state[removed_line_id]
            return removed_line_id
        return None
    
    def remove_line_by_id(self, line_id):
        '''
        Удаляет линию по её уникальному ID
        Возвращает True если линия была удалена, False если не найдена
        '''
        for i, (lid, _) in enumerate(self.lines):
            if lid == line_id:
                self.lines.pop(i)
                if line_id in self.tracks:
                    del self.tracks[line_id]
                if line_id in self.auto_perp_state:
                    del self.auto_perp_state[line_id]
                return True
        return False

    @staticmethod
    def _normalize_vec(v):
        try:
            v = np.array(v, dtype=np.float64)
            n = float(np.hypot(v[0], v[1]))
            if not np.isfinite(n) or n <= 1e-12:
                return None
            return v / n
        except Exception:
            return None

    @staticmethod
    def _wrap_angle_rad(a):
        try:
            a = float(a)
        except Exception:
            return 0.0
        pi = float(np.pi)
        return (a + pi) % (2.0 * pi) - pi

    def auto_correct_lines_perpendicular(self, edges_mask, mask_shape, offsets=(0,0), reduce_resolution=False):
        """
        edges_mask: бинарная маска границ ROI (в координатах ROI, как в измерениях)
        mask_shape: (h,w) ROI для edges_mask
        offsets: (x1,y1) смещение ROI относительно исходного кадра
        reduce_resolution: если True, edges_mask в 2 раза меньше по каждой оси относительно ROI исходного кадра
        """
        if edges_mask is None:
            return
        try:
            h, w = int(mask_shape[0]), int(mask_shape[1])
        except Exception:
            return
        if h <= 0 or w <= 0:
            return
        if getattr(edges_mask, 'size', 0) == 0:
            return

        try:
            x1, y1 = int(offsets[0]), int(offsets[1])
        except Exception:
            x1, y1 = 0, 0

        max_ang_per_frame_deg = float(getattr(self, 'auto_perp_max_angle_deg', 5) or 5)
        max_total_deg = float(getattr(self, 'auto_perp_max_total_deg', 45) or 45)
        alpha = float(getattr(self, 'auto_perp_smooth_alpha', 0.85) or 0.85)
        # В UI по умолчанию alpha может быть очень близок к 1.0 (например 0.9625),
        # что делает поворот почти незаметным. Для автоперпендикуляра даём ограничение сверху.
        alpha = float(min(alpha, 0.90))

        max_ang_per_frame_rad = float(np.deg2rad(max_ang_per_frame_deg))
        max_total_rad = float(np.deg2rad(max_total_deg))

        for i, (line_id, (pt1, pt2)) in enumerate(list(self.lines)):
            try:
                orig_cx = 0.5 * (float(pt1[0]) + float(pt2[0]))
                orig_cy = 0.5 * (float(pt1[1]) + float(pt2[1]))

                cx = orig_cx - float(x1)
                cy = orig_cy - float(y1)
                if reduce_resolution:
                    cx = cx / 2.0
                    cy = cy / 2.0

                if not (0.0 <= cx < float(w) and 0.0 <= cy < float(h)):
                    continue

                dx = float(pt2[0]) - float(pt1[0])
                dy = float(pt2[1]) - float(pt1[1])
                cur_dir = self._normalize_vec([dx, dy])
                if cur_dir is None:
                    continue

                state = self.auto_perp_state.get(line_id)
                if state is None:
                    state = {
                        'dir': None,
                        'base_angle': None,   # угол разреза при первом включении перпендикуляра
                    }

                # Фиксируем базовый угол при первом кадре — от него считаем max_total_deg
                if state.get('base_angle') is None:
                    state['base_angle'] = float(np.arctan2(cur_dir[1], cur_dir[0]))

                # В этом режиме целимся в перпендикуляр к центральной линии сосуда.
                # Для этого ищем 2 ближайших пересечения с границей вдоль текущей линии разреза
                # (в обе стороны от центра). Вектор между этими точками — поперечник сосуда,
                # значит направление разреза должно стремиться к этому вектору.

                # Ищем пересечения вдоль текущей линии (в координатах маски)
                # DDA + 8-neighborhood как замыкание диагоналей.
                def find_cross(dir_sign):
                    line_len = float(np.hypot(dx, dy))
                    max_dist = int(min(max(w, h) // 2, max(10.0, line_len * 0.75)))
                    x = float(cx) + 0.5
                    y = float(cy) + 0.5
                    vx = float(dir_sign) * float(cur_dir[0])
                    vy = float(dir_sign) * float(cur_dir[1])
                    if abs(vx) < 1e-12 and abs(vy) < 1e-12:
                        return None

                    ix = int(np.floor(x))
                    iy = int(np.floor(y))
                    step_x = 1 if vx > 0 else (-1 if vx < 0 else 0)
                    step_y = 1 if vy > 0 else (-1 if vy < 0 else 0)
                    inv_vx = (1.0 / abs(vx)) if abs(vx) > 1e-12 else float('inf')
                    inv_vy = (1.0 / abs(vy)) if abs(vy) > 1e-12 else float('inf')
                    next_x = (float(ix + 1) if step_x > 0 else float(ix))
                    next_y = (float(iy + 1) if step_y > 0 else float(iy))
                    t_max_x = (next_x - x) / vx if step_x != 0 else float('inf')
                    t_max_y = (next_y - y) / vy if step_y != 0 else float('inf')
                    t_delta_x = inv_vx
                    t_delta_y = inv_vy

                    def has_edge_8n(xi, yi):
                        if xi < 0 or xi >= w or yi < 0 or yi >= h:
                            return False
                        if edges_mask[yi, xi] > 0:
                            return True

                        x0n = max(0, xi - 1)
                        x1n = min(w - 1, xi + 1)
                        y0n = max(0, yi - 1)
                        y1n = min(h - 1, yi + 1)
                        return bool(np.any(edges_mask[y0n:y1n + 1, x0n:x1n + 1] > 0))

                    prev_ix, prev_iy = ix, iy
                    for _ in range(max_dist + 1):
                        if ix < 0 or ix >= w or iy < 0 or iy >= h:
                            break
                        if has_edge_8n(ix, iy):
                            # Возвращаем клетку "изнутри": предыдущую, если текущая уже edge.
                            if 0 <= ix < w and 0 <= iy < h and edges_mask[iy, ix] > 0:
                                return (prev_ix, prev_iy)
                            return (ix, iy)
                        prev_ix, prev_iy = ix, iy
                        if t_max_x < t_max_y:
                            ix += step_x
                            t_max_x += t_delta_x

                        elif t_max_y < t_max_x:
                            iy += step_y
                            t_max_y += t_delta_y
                        else:
                            ix += step_x
                            iy += step_y
                            t_max_x += t_delta_x
                            t_max_y += t_delta_y
                    return None

                cpos = find_cross(+1)
                cneg = find_cross(-1)
                if cpos is None or cneg is None:
                    self.auto_perp_state[line_id] = state
                    continue

                v_cross = np.array([float(cpos[0] - cneg[0]), float(cpos[1] - cneg[1])], dtype=np.float64)
                target_dir = self._normalize_vec(v_cross)
                if target_dir is None:
                    self.auto_perp_state[line_id] = state
                    continue

                # Экспоненциальное сглаживание целевого направления разреза
                prev_dir = self._normalize_vec(state['dir']) if state.get('dir') is not None else None
                if prev_dir is None:
                    prev_dir = target_dir
                if float(np.dot(prev_dir, target_dir)) < 0.0:
                    target_dir = -target_dir
                new_dir = self._normalize_vec(alpha * prev_dir + (1.0 - alpha) * target_dir)
                if new_dir is None:
                    self.auto_perp_state[line_id] = state
                    continue

                if float(np.dot(new_dir, cur_dir)) < 0.0:
                    new_dir = -new_dir

                # Ограничение 1: поворот не более max_ang_per_frame_rad за кадр
                ang_cur = float(np.arctan2(cur_dir[1], cur_dir[0]))
                ang_new = float(np.arctan2(new_dir[1], new_dir[0]))
                d_ang = self._wrap_angle_rad(ang_new - ang_cur)
                if abs(d_ang) > max_ang_per_frame_rad:
                    d_ang = float(np.clip(d_ang, -max_ang_per_frame_rad, max_ang_per_frame_rad))
                    ang_new = ang_cur + d_ang
                    new_dir = self._normalize_vec([np.cos(ang_new), np.sin(ang_new)])
                    if new_dir is None:
                        self.auto_perp_state[line_id] = state
                        continue

                # Ограничение 2: суммарный угол от базового не превышает max_total_rad
                # base_angle — угол самой линии при создании state, new_dir — направление разреза
                base_angle = float(state['base_angle'])
                ang_final = float(np.arctan2(new_dir[1], new_dir[0]))
                d_from_base = self._wrap_angle_rad(ang_final - base_angle)
                if abs(d_from_base) > max_total_rad:
                    d_from_base = float(np.clip(d_from_base, -max_total_rad, max_total_rad))
                    ang_final = base_angle + d_from_base
                    new_dir = self._normalize_vec([np.cos(ang_final), np.sin(ang_final)])
                    if new_dir is None:
                        self.auto_perp_state[line_id] = state
                        continue

                state['dir'] = new_dir
                self.auto_perp_state[line_id] = state

                # Вращаем вокруг зафиксированного центра
                L = float(np.hypot(dx, dy))
                if not np.isfinite(L):
                    continue
                L = max(10.0, L)
                half_len = 0.5 * L

                new_pt1 = (int(round(orig_cx - new_dir[0] * half_len)),
                           int(round(orig_cy - new_dir[1] * half_len)))
                new_pt2 = (int(round(orig_cx + new_dir[0] * half_len)),
                           int(round(orig_cy + new_dir[1] * half_len)))
                self.lines[i] = (line_id, (new_pt1, new_pt2))
            except Exception:
                continue

    def apply_center_pull(self, edge_mask, offsets=(0, 0), reduce_resolution=False, pull_rate=0.05):
        """
        Плавная тяга центров всех линий к середине сосуда — вызывается каждый кадр при трекинге.
        pull_rate=0.05 означает 5% от смещения к центру за кадр.
        """
        if edge_mask is None or not self.lines:
            return
        try:
            h_m, w_m = edge_mask.shape[:2]
            x1_off, y1_off = int(offsets[0]), int(offsets[1])
        except Exception:
            return

        for i, (lid, (pt1, pt2)) in enumerate(list(self.lines)):
            try:
                cx = 0.5 * (float(pt1[0]) + float(pt2[0]))
                cy = 0.5 * (float(pt1[1]) + float(pt2[1]))
                ldx = float(pt2[0]) - float(pt1[0])
                ldy = float(pt2[1]) - float(pt1[1])
                L_line = float(np.hypot(ldx, ldy))
                if L_line < 5.0:
                    continue
                dir_v = np.array([ldx / L_line, ldy / L_line])

                cx_m = cx - float(x1_off)
                cy_m = cy - float(y1_off)
                if reduce_resolution:
                    cx_m /= 2.0
                    cy_m /= 2.0
                if not (0.0 <= cx_m < w_m and 0.0 <= cy_m < h_m):
                    continue

                max_s = int(L_line // 2) + 1
                dp, dn = max_s, max_s
                for d in range(1, max_s + 1):
                    px = int(round(cx_m + dir_v[0] * d))
                    py = int(round(cy_m + dir_v[1] * d))
                    if 0 <= px < w_m and 0 <= py < h_m and edge_mask[py, px] > 0:
                        dp = d
                        break
                for d in range(1, max_s + 1):
                    px = int(round(cx_m - dir_v[0] * d))
                    py = int(round(cy_m - dir_v[1] * d))
                    if 0 <= px < w_m and 0 <= py < h_m and edge_mask[py, px] > 0:
                        dn = d
                        break

                offset_along = 0.5 * float(dp - dn)
                if reduce_resolution:
                    offset_along *= 2.0
                if abs(offset_along) < 0.1:
                    continue

                pull = offset_along * 0.05
                sx = pull * dir_v[0]
                sy = pull * dir_v[1]
                new_pt1 = (float(pt1[0]) + sx, float(pt1[1]) + sy)
                new_pt2 = (float(pt2[0]) + sx, float(pt2[1]) + sy)
                self.lines[i] = (lid, (new_pt1, new_pt2))
            except Exception:
                continue

    def center_line_on_vessel(self, line_id, edge_mask, offsets=(0, 0), reduce_resolution=False):
        """
        Одноразово сдвигает центр линии к центру сосуда — туда, где расстояния до обеих
        границ вдоль линии примерно равны. Угол и длина линии не меняются.
        edge_mask: бинарная маска границ (координаты ROI / уменьшенного ROI)
        offsets: (x1, y1) смещение ROI в исходных координатах
        """
        try:
            line = None
            line_idx = None
            for idx, (lid, pts) in enumerate(self.lines):
                if lid == line_id:
                    line = pts
                    line_idx = idx
                    break
            if line is None or edge_mask is None:
                return False

            pt1, pt2 = line
            x1, y1 = int(offsets[0]), int(offsets[1])
            h_mask, w_mask = edge_mask.shape[:2]

            orig_cx = 0.5 * (float(pt1[0]) + float(pt2[0]))
            orig_cy = 0.5 * (float(pt1[1]) + float(pt2[1]))
            dx = float(pt2[0]) - float(pt1[0])
            dy = float(pt2[1]) - float(pt1[1])
            L = float(np.hypot(dx, dy))
            if L < 5.0:
                return False
            dir_vec = np.array([dx / L, dy / L], dtype=np.float64)

            # Центр в координатах маски
            cx_m = orig_cx - float(x1)
            cy_m = orig_cy - float(y1)
            if reduce_resolution:
                cx_m /= 2.0
                cy_m /= 2.0

            if not (0.0 <= cx_m < w_mask and 0.0 <= cy_m < h_mask):
                return False

            max_search = int(L // 2) + 1

            def find_edge(start_x, start_y, direction):
                for d in range(1, max_search + 1):
                    px = int(round(start_x + direction * dir_vec[0] * d))
                    py = int(round(start_y + direction * dir_vec[1] * d))
                    if px < 0 or px >= w_mask or py < 0 or py >= h_mask:
                        return d
                    if edge_mask[py, px] > 0:
                        return d
                return max_search

            d_pos = find_edge(cx_m, cy_m, +1.0)
            d_neg = find_edge(cx_m, cy_m, -1.0)

            # Смещение к центру: половина разницы расстояний, вдоль оси линии
            offset_along = 0.5 * (d_pos - d_neg)  # в пикселях маски

            if abs(offset_along) < 0.5:
                return False

            # Переводим смещение обратно в исходные координаты
            if reduce_resolution:
                offset_along *= 2.0

            shift_x = offset_along * dir_vec[0]
            shift_y = offset_along * dir_vec[1]

            new_cx = orig_cx - shift_x
            new_cy = orig_cy - shift_y
            half_len = L * 0.5

            new_pt1 = (int(round(new_cx - dir_vec[0] * half_len)),
                       int(round(new_cy - dir_vec[1] * half_len)))
            new_pt2 = (int(round(new_cx + dir_vec[0] * half_len)),
                       int(round(new_cy + dir_vec[1] * half_len)))
            self.lines[line_idx] = (line_id, (new_pt1, new_pt2))

            # Сбрасываем base_angle в auto_perp_state если есть — центр изменился
            if line_id in self.auto_perp_state:
                self.auto_perp_state[line_id]['base_angle'] = None

            return True
        except Exception:
            return False

    def init_track_for_line(self, line_id, frame_bgr_or_gray):
        try:
            line = None
            for lid, (pt1, pt2) in self.lines:
                if lid == line_id:
                    line = (pt1, pt2)
                    break
            if line is None or frame_bgr_or_gray is None:
                return False

            pt1, pt2 = line
            if len(frame_bgr_or_gray.shape) == 3:
                gray = cv2.cvtColor(frame_bgr_or_gray, cv2.COLOR_BGR2GRAY)
            else:
                gray = frame_bgr_or_gray
            if gray is None:
                return False
            if gray.dtype != np.uint8:
                gray = np.clip(gray, 0, 255).astype(np.uint8)
            h, w = gray.shape[:2]
            if h <= 0 or w <= 0:
                return False

            cx = int(round((float(pt1[0]) + float(pt2[0])) / 2.0))
            cy = int(round((float(pt1[1]) + float(pt2[1])) / 2.0))
            cx = max(0, min(w - 1, cx))
            cy = max(0, min(h - 1, cy))

            track = self.tracks.get(line_id)
            if track is None:
                track = TrackState()

            half = int(track.bbox_half_size) if track.bbox_half_size is not None else 30
            half = max(5, half)
            x0 = max(0, cx - half)
            y0 = max(0, cy - half)
            x1 = min(w, cx + half + 1)
            y1 = min(h, cy + half + 1)
            roi = gray[y0:y1, x0:x1]

            pts = None
            if roi.size > 0 and roi.shape[0] >= 5 and roi.shape[1] >= 5:
                pts = cv2.goodFeaturesToTrack(roi, maxCorners=30, qualityLevel=0.01, minDistance=3)

            if pts is None:
                track.prev_pts = None
            else:
                pts_full = pts.astype(np.float32).copy()
                pts_full[:, 0, 0] += float(x0)
                pts_full[:, 0, 1] += float(y0)
                track.prev_pts = pts_full
            track.enabled = True

            track.lost_count = 0
            track.last_center = (cx, cy)
            self.tracks[line_id] = track
            return track.enabled
        except Exception:
            return False

    def update_tracks(self, prev_gray_full, curr_gray_full, frame_shape,
                      edge_mask=None, mask_offsets=(0, 0), reduce_resolution=False):
        if prev_gray_full is None or curr_gray_full is None:
            return
        try:
            h, w = frame_shape[:2]
        except Exception:
            return
        if h <= 0 or w <= 0:
            return

        lost_threshold = 10

        for line_id, track in list(self.tracks.items()):
            if track is None or not getattr(track, 'enabled', False):
                continue
            try:
                prev_pts = getattr(track, 'prev_pts', None)
                if prev_pts is None or len(prev_pts) == 0:
                    track.lost_count += 1
                    if track.lost_count > lost_threshold:
                        track.enabled = False
                    continue

                next_pts, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray_full, curr_gray_full, prev_pts, None)
                if next_pts is None or status is None:
                    track.lost_count += 1
                    if track.lost_count > lost_threshold:
                        track.enabled = False
                    continue

                status = status.reshape(-1)
                good_old = prev_pts[status == 1]
                good_new = next_pts[status == 1]
                min_pts = int(getattr(track, 'min_pts', 1) or 1)
                if good_new is None or len(good_new) < min_pts:
                    track.lost_count += 1
                    if track.lost_count > lost_threshold:
                        track.enabled = False
                    continue

                diffs = good_new - good_old
                dx = float(np.median(diffs[:, 0, 0]))
                dy = float(np.median(diffs[:, 0, 1]))
                if not np.isfinite(dx) or not np.isfinite(dy):
                    track.lost_count += 1
                    if track.lost_count > lost_threshold:
                        track.enabled = False
                    continue

                max_move = int(getattr(track, 'max_move_px', 0) or 0)
                if max_move > 0 and (abs(dx) > max_move or abs(dy) > max_move):
                    track.lost_count += 1
                    if track.lost_count > lost_threshold:
                        track.enabled = False
                    continue

                found = False
                for i, (lid, (pt1, pt2)) in enumerate(self.lines):
                    if lid != line_id:
                        continue
                    new_pt1 = (float(pt1[0]) + dx, float(pt1[1]) + dy)
                    new_pt2 = (float(pt2[0]) + dx, float(pt2[1]) + dy)
                    new_pt1 = (max(0.0, min(float(w - 1), new_pt1[0])), max(0.0, min(float(h - 1), new_pt1[1])))
                    new_pt2 = (max(0.0, min(float(w - 1), new_pt2[0])), max(0.0, min(float(h - 1), new_pt2[1])))
                    self.lines[i] = (lid, (new_pt1, new_pt2))
                    track.last_center = ((new_pt1[0] + new_pt2[0]) / 2.0, (new_pt1[1] + new_pt2[1]) / 2.0)
                    found = True

                    # Плавная тяга к центру сосуда: добавляем 5% от смещения к центру за кадр
                    if found and edge_mask is not None:
                        try:
                            cx_new = (new_pt1[0] + new_pt2[0]) * 0.5
                            cy_new = (new_pt1[1] + new_pt2[1]) * 0.5
                            ldx = new_pt2[0] - new_pt1[0]
                            ldy = new_pt2[1] - new_pt1[1]
                            L_line = float(np.hypot(ldx, ldy))
                            if L_line >= 5.0:
                                dir_v = np.array([ldx / L_line, ldy / L_line])
                                x1_off, y1_off = int(mask_offsets[0]), int(mask_offsets[1])
                                h_m, w_m = edge_mask.shape[:2]
                                cx_m = cx_new - float(x1_off)
                                cy_m = cy_new - float(y1_off)
                                if reduce_resolution:
                                    cx_m /= 2.0
                                    cy_m /= 2.0
                                if 0.0 <= cx_m < w_m and 0.0 <= cy_m < h_m:
                                    max_s = int(L_line // 2) + 1
                                    dp, dn = max_s, max_s
                                    for d in range(1, max_s + 1):
                                        px = int(round(cx_m + dir_v[0] * d))
                                        py = int(round(cy_m + dir_v[1] * d))
                                        if 0 <= px < w_m and 0 <= py < h_m and edge_mask[py, px] > 0:
                                            dp = d; break
                                    for d in range(1, max_s + 1):
                                        px = int(round(cx_m - dir_v[0] * d))
                                        py = int(round(cy_m - dir_v[1] * d))
                                        if 0 <= px < w_m and 0 <= py < h_m and edge_mask[py, px] > 0:
                                            dn = d; break
                                    offset_along = 0.5 * (dp - dn)
                                    if reduce_resolution:
                                        offset_along *= 2.0
                                    # 5% тяги за кадр — быстрее возвращает линию к центру сосуда
                                    pull = offset_along * 0.05
                                    shift_x = pull * dir_v[0]
                                    shift_y = pull * dir_v[1]
                                    hl = L_line * 0.5
                                    p1x = new_pt1[0] + shift_x
                                    p1y = new_pt1[1] + shift_y
                                    p2x = new_pt2[0] + shift_x
                                    p2y = new_pt2[1] + shift_y
                                    p1x = max(0.0, min(float(w - 1), p1x))
                                    p1y = max(0.0, min(float(h - 1), p1y))
                                    p2x = max(0.0, min(float(w - 1), p2x))
                                    p2y = max(0.0, min(float(h - 1), p2y))
                                    self.lines[i] = (lid, ((p1x, p1y), (p2x, p2y)))
                                    track.last_center = ((p1x + p2x) / 2.0, (p1y + p2y) / 2.0)
                        except Exception:
                            pass
                    break

                if not found:
                    track.enabled = False
                    continue

                track.prev_pts = good_new.astype(np.float32)
                track.lost_count = 0
            except Exception:
                try:
                    track.lost_count += 1
                    if track.lost_count > lost_threshold:
                        track.enabled = False
                except Exception:
                    pass
                continue

    @staticmethod
    def _point_to_segment_dist(pt, p1, p2):
        # pt, p1, p2: (x, y)
        pt = np.array(pt, dtype=np.float32)
        p1 = np.array(p1, dtype=np.float32)
        p2 = np.array(p2, dtype=np.float32)
        if np.all(p1 == p2):
            return np.linalg.norm(pt - p1)
        v = p2 - p1
        w = pt - p1
        t = np.dot(w, v) / np.dot(v, v)
        t = np.clip(t, 0, 1)
        proj = p1 + t * v
        return np.linalg.norm(pt - proj)

    def calc_vessel_width(self, edge_mask, orig_shape):
        '''
        edge_mask: бинарная маска границ (np.uint8, 0/255), размер как исходный кадр
        orig_shape: (h, w) исходного кадра
        Возвращает словарь {line_id: width} для всех линий (или None, если линий нет)
        '''
        if not self.lines:
            return None
        h, w = orig_shape
        widths = {}
        for line_id, (pt1, pt2) in self.lines:
            # Центр линии
            cx = int((pt1[0] + pt2[0]) / 2)
            cy = int((pt1[1] + pt2[1]) / 2)
            # Вектор направления
            dx = pt2[0] - pt1[0]
            dy = pt2[1] - pt1[1]
            length = np.hypot(dx, dy)
            if length == 0:
                widths[line_id] = 0
                continue
            dir_vec = np.array([dx, dy]) / length
            # Поиск до границы в обе стороны от центра
            def dist_to_edge(cx, cy, dir_sign):
                for d in range(1, int(length//2)+1):
                    x = int(round(cx + dir_sign * dir_vec[0] * d))
                    y = int(round(cy + dir_sign * dir_vec[1] * d))
                    if x < 0 or x >= w or y < 0 or y >= h:
                        break
                    if edge_mask[y, x] > 0:
                        return d
                return int(length//2)
            d1 = dist_to_edge(cx, cy, +1)
            d2 = dist_to_edge(cx, cy, -1)
            vessel_width = d1 + d2
            widths[line_id] = vessel_width
        return widths

    def calc_vessel_width_in_original_coords(self, edge_mask, orig_shape, lines_override=None, zoom_params=None, display_shape=None):
        lines = lines_override if lines_override is not None else self.lines
        if not lines:
            return None, []
        h, w = orig_shape
        widths = {}
        cross_points = []
        for line_id, (pt1, pt2) in lines:
            cx = int((pt1[0] + pt2[0]) / 2)
            cy = int((pt1[1] + pt2[1]) / 2)
            dx = pt2[0] - pt1[0]
            dy = pt2[1] - pt1[1]
            length = np.hypot(dx, dy)
            if length == 0:
                widths[line_id] = 0
                cross_points.append((None, None))
                continue

            dir_vec = np.array([dx, dy], dtype=np.float64) / float(length)

            def dist_to_edge(cx_i, cy_i, dir_sign):
                max_dist = min(int(length // 2), max(w, h) // 2)

                def has_edge_8n(xi, yi):
                    if xi < 0 or xi >= w or yi < 0 or yi >= h:
                        return False
                    if edge_mask[yi, xi] > 0:
                        return True
                    x0 = max(0, xi - 1)
                    x1 = min(w - 1, xi + 1)
                    y0 = max(0, yi - 1)
                    y1 = min(h - 1, yi + 1)
                    return bool(np.any(edge_mask[y0:y1 + 1, x0:x1 + 1] > 0))

                def pick_edge_near_point(px0, py0, dir_u, radius=2):
                    # Ищем edge-пиксель поблизости от точки на линии, чтобы "приклеить" синюю точку к границе.
                    # Выбираем пиксель, который:
                    # 1) действительно edge
                    # 2) ближе всего к линии (минимум поперечного отклонения)
                    # 3) находится не "за" границей: его проекция вдоль направления >= проекции точки на линии
                    best = None
                    best_key = None

                    for yy in range(max(0, int(py0) - radius), min(h - 1, int(py0) + radius) + 1):
                        for xx in range(max(0, int(px0) - radius), min(w - 1, int(px0) + radius) + 1):
                            if edge_mask[yy, xx] <= 0:
                                continue
                            rx = float(xx - cx_i)
                            ry = float(yy - cy_i)
                            along = rx * float(dir_u[0]) + ry * float(dir_u[1])
                            if along < 0:
                                continue
                            # поперечная ошибка до линии
                            err = abs(rx * float(dir_u[1]) - ry * float(dir_u[0]))
                            dist = float(np.hypot(float(xx - px0), float(yy - py0)))
                            key = (err, dist, -along)
                            if best_key is None or key < best_key:
                                best_key = key
                                best = (xx, yy)
                    return best

                x = float(cx_i) + 0.5
                y = float(cy_i) + 0.5
                vx = float(dir_sign) * float(dir_vec[0])
                vy = float(dir_sign) * float(dir_vec[1])

                if not np.isfinite(vx) or not np.isfinite(vy):
                    return max_dist, None
                if abs(vx) < 1e-12 and abs(vy) < 1e-12:
                    return max_dist, None

                ix = int(np.floor(x))
                iy = int(np.floor(y))

                step_x = 1 if vx > 0 else (-1 if vx < 0 else 0)
                step_y = 1 if vy > 0 else (-1 if vy < 0 else 0)

                inv_vx = (1.0 / abs(vx)) if abs(vx) > 1e-12 else float('inf')
                inv_vy = (1.0 / abs(vy)) if abs(vy) > 1e-12 else float('inf')

                next_x = (float(ix + 1) if step_x > 0 else float(ix))
                next_y = (float(iy + 1) if step_y > 0 else float(iy))

                t_max_x = (next_x - x) / vx if step_x != 0 else float('inf')
                t_max_y = (next_y - y) / vy if step_y != 0 else float('inf')
                t_delta_x = inv_vx
                t_delta_y = inv_vy

                step_count = 0
                for _ in range(max_dist + 1):
                    if ix < 0 or ix >= w or iy < 0 or iy >= h:
                        break

                    if has_edge_8n(ix, iy):
                        d_along = max(1, min(max_dist, int(step_count)))

                        # Синяя точка должна лежать на линии разреза.
                        px = int(round(float(cx_i) + float(dir_sign) * float(dir_vec[0]) * float(d_along)))
                        py = int(round(float(cy_i) + float(dir_sign) * float(dir_vec[1]) * float(d_along)))
                        px = max(0, min(w - 1, px))
                        py = max(0, min(h - 1, py))

                        # Пытаемся "приклеить" к реальному edge-пикселю рядом с точкой на линии.
                        dir_u = np.array([float(dir_sign) * float(dir_vec[0]), float(dir_sign) * float(dir_vec[1])], dtype=np.float64)
                        nu = float(np.hypot(dir_u[0], dir_u[1]))
                        if np.isfinite(nu) and nu > 1e-12:
                            dir_u = dir_u / nu
                        edge_pt = pick_edge_near_point(px, py, dir_u, radius=2)
                        if edge_pt is not None:
                            return d_along, edge_pt

                        # Если не нашли, оставляем точку на линии как fallback.
                        # Если мы оказались "за" стенкой (попали в edge), сдвигаем внутрь на 1 пиксель.
                        if edge_mask[py, px] > 0:
                            px2 = int(round(float(px) - float(dir_sign) * float(dir_vec[0])))
                            py2 = int(round(float(py) - float(dir_sign) * float(dir_vec[1])))
                            if 0 <= px2 < w and 0 <= py2 < h and edge_mask[py2, px2] == 0:
                                px, py = px2, py2
                        return d_along, (px, py)

                    if t_max_x < t_max_y:
                        ix += step_x
                        t_max_x += t_delta_x
                    elif t_max_y < t_max_x:
                        iy += step_y
                        t_max_y += t_delta_y
                    else:
                        ix += step_x
                        iy += step_y
                        t_max_x += t_delta_x
                        t_max_y += t_delta_y

                    step_count += 1

                return max_dist, None

            d1, cross1 = dist_to_edge(cx, cy, +1)
            d2, cross2 = dist_to_edge(cx, cy, -1)
            vessel_width = d1 + d2
            widths[line_id] = vessel_width
            cross_points.append((cross1, cross2))

        return widths, cross_points
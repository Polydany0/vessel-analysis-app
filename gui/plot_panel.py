# gui/plot_panel.py
# Блок для отображения графиков изменения ширины сосудов во времени для неограниченного количества линий разреза.
# Использует matplotlib для построения графиков, интегрирован в PyQt5 через FigureCanvasQTAgg.

from PyQt5.QtWidgets import QGroupBox, QVBoxLayout, QWidget, QHBoxLayout, QScrollArea, QLabel, QToolButton, QSizePolicy, QFrame
from PyQt5.QtCore import Qt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import matplotlib.cm as cm

class PlotPanel(QGroupBox):
    def __init__(self, parent=None):
        super().__init__("Графики ширины сосудов")
        self.setCheckable(False)
        self.setLayout(QVBoxLayout())
        self.video_display = None  # Будет установлено из main_window
        # Контейнер для графиков
        self.plots_widget = QWidget()
        self.plots_layout = QHBoxLayout()
        self.plots_widget.setLayout(self.plots_layout)
        self.layout().addWidget(self.plots_widget)
        self.plot_container = QWidget()
        self.plot_container_layout = QVBoxLayout()
        self.plot_container.setLayout(self.plot_container_layout)
        # Инициализация одного графика
        self.figure = Figure(figsize=(8, 4))
        self.canvas = FigureCanvas(self.figure)
        # Добавляем панель навигации для интерактивности (zoom, pan и т.д.)
        self.toolbar = NavigationToolbar(self.canvas, self)
        # Переводим панель навигации на русский
        self._translate_toolbar()
        # Панель с кнопками удаления разрезов
        self.cuts_panel = QScrollArea()
        self.cuts_panel.setWidgetResizable(True)
        self.cuts_panel.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.cuts_panel.setMinimumWidth(170)
        self.cuts_panel.setFrameShape(QFrame.NoFrame)
        self.cuts_content = QWidget()
        self.cuts_layout = QVBoxLayout()
        self.cuts_layout.setContentsMargins(5, 5, 5, 5)
        self.cuts_content.setLayout(self.cuts_layout)
        self.cuts_panel.setWidget(self.cuts_content)
        # Сначала график, потом панель кнопок, потом панель навигации внизу
        self.plot_container_layout.addWidget(self.canvas)
        self.plot_container_layout.addWidget(self.toolbar)
        self.plots_layout.addWidget(self.plot_container, 1)
        self.plots_layout.addWidget(self.cuts_panel)
        self.video_display = None  # Будет установлено из main_window
        self.fps = 1.0  # FPS по умолчанию
        # Динамические данные для неограниченного количества разрезов
        # Используем словари с line_id как ключами для сохранения уникальных номеров
        self.data = {}  # словарь {line_id: [width_history]}
        self.start_frames = {}  # словарь {line_id: start_frame}
        self.delete_buttons = []  # список кнопок удаления
        # Цвета для графиков (циклически используем colormap)
        try:
            self.colormap = cm.get_cmap('tab10')
        except:
            # Для старых версий matplotlib
            self.colormap = plt.cm.get_cmap('tab10')
        self.clear_all()

    def set_fps(self, fps):
        """Устанавливает FPS видео для конвертации кадров в секунды"""
        self.fps = max(0.1, fps)  # Защита от нулевого FPS

    def _translate_toolbar(self):
        """Переводит панель навигации matplotlib на русский и убирает ненужные кнопки"""
        # Словарь переводов для tooltips
        tooltip_translations = {
            'Home': 'Вернуться к исходному виду',
            'Back': 'Вернуться к предыдущему виду',
            'Forward': 'Перейти к следующему виду',
            'Pan': 'Панорамирование графика (зажать левую кнопку мыши и перемещать)',
            'Zoom': 'Масштабирование графика (зажать левую кнопку мыши и перемещать)',
            'Save': 'Сохранить график',
            'Customize': 'Настройки графика',
            'Subplots': 'Настройка осей',
            'figure options': 'Настройки графика',
            'figure': 'Настройки графика'
        }
        
        actions_to_remove = []
        # Переводим tooltips и убираем ненужные кнопки
        for action in self.toolbar.actions():
            tooltip = action.toolTip().lower()
            text = action.text().lower()
            
            # Убираем кнопку Configure subplots
            if 'subplots' in tooltip or 'subplots' in text or ('configure' in tooltip and 'subplots' in tooltip):
                actions_to_remove.append(action)
                continue
            
            # Убираем кнопку figure options
            if ('figure' in tooltip and 'option' in tooltip) or ('figure' in text and 'option' in text):
                actions_to_remove.append(action)
                continue
            
            # Убираем кнопку Customize (она тоже связана с figure options)
            if 'customize' in tooltip and ('figure' in tooltip or 'subplot' not in tooltip):
                actions_to_remove.append(action)
                continue
            
            # Переводим остальные кнопки
            if tooltip:
                for eng, rus in tooltip_translations.items():
                    if eng.lower() in tooltip:
                        action.setToolTip(rus)
                        break
            
            # Также переводим текст кнопок, если они есть
            if text:
                for eng, rus in tooltip_translations.items():
                    if eng.lower() in text:
                        action.setText(rus)
                        break
        
        # Удаляем ненужные кнопки
        for action in actions_to_remove:
            self.toolbar.removeAction(action)

    def set_video_display(self, video_display):
        """Устанавливает ссылку на video_display для доступа к user_lines"""
        self.video_display = video_display

    def clear_all(self):
        self.data = {}
        self.start_frames = {}
        self._update_delete_buttons()
        self.update_plot()

    def _update_delete_buttons(self):
        """Обновляет кнопки удаления разрезов"""
        # Удаляем старые элементы из layout (включая stretch)
        while self.cuts_layout.count():
            item = self.cuts_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self.delete_buttons = []
        
        # Создаем новые кнопки для каждого разреза по line_id
        # Сортируем line_id для правильного порядка отображения
        if self.video_display and hasattr(self.video_display, 'user_lines'):
            line_ids = [line_id for line_id, _ in self.video_display.user_lines.lines]
            line_ids.sort()  # Сортируем для правильного порядка
        else:
            line_ids = sorted(self.data.keys())
        
        for line_id in line_ids:
            row = QWidget()
            row_layout = QHBoxLayout()
            row_layout.setContentsMargins(0, 0, 0, 0)
            row.setLayout(row_layout)

            label = QLabel(f"Разрез {line_id}")
            label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)

            delete_btn = QToolButton()
            delete_btn.setText("✕")
            delete_btn.setToolTip(f"Удалить разрез {line_id}")
            delete_btn.setAutoRaise(True)
            delete_btn.setFixedSize(20, 20)
            delete_btn.setStyleSheet(
                "QToolButton { border: none; font-weight: bold; }"
                "QToolButton:hover { color: #c00; }"
            )
            delete_btn.clicked.connect(lambda checked=False, lid=line_id: self.remove_cut_by_id(lid))

            row_layout.addWidget(label)
            row_layout.addWidget(delete_btn)

            self.delete_buttons.append(row)
            self.cuts_layout.addWidget(row)

        self.cuts_layout.addStretch()

    def remove_cut_by_id(self, line_id):
        """Удаляет разрез по его уникальному ID"""
        if self.video_display is None:
            return
        
        # Удаляем линию из user_lines по ID
        self.video_display.user_lines.remove_line_by_id(line_id)
        
        # Удаляем данные графика
        if line_id in self.data:
            del self.data[line_id]
        if line_id in self.start_frames:
            del self.start_frames[line_id]
        
        # Удаляем из video_display
        if line_id in self.video_display.width_history:
            del self.video_display.width_history[line_id]
        if line_id in self.video_display.line_start_frames:
            del self.video_display.line_start_frames[line_id]
        
        # Обновляем кнопки и график
        self._update_delete_buttons()
        self.update_plot()
        
        # Перерисовываем видео
        if self.video_display:
            self.video_display.redraw_current_frame()

    def update_plot(self):
        self.figure.clear()
        ax = self.figure.add_subplot(111)

        scale = 1.0
        if self.video_display is not None:
            try:
                scale = float(getattr(self.video_display, 'um_per_px', 1.0))
            except Exception:
                scale = 1.0
        if scale <= 0:
            scale = 1.0
        
        # Сортируем line_id для правильного порядка отображения
        line_ids = sorted(self.data.keys())
        
        # Строим все линии на одном графике
        for idx, line_id in enumerate(line_ids):
            if line_id in self.data and self.data[line_id] and line_id in self.start_frames and self.start_frames[line_id] is not None:
                # Начинаем с момента, когда линия была добавлена (в секундах)
                start_frame = self.start_frames[line_id]
                start_time = start_frame / self.fps if self.fps > 0 else start_frame
                
                # Временные метки для каждого измерения (в секундах)
                time_points = []
                for i in range(len(self.data[line_id])):
                    current_frame = start_frame + i
                    current_time = current_frame / self.fps if self.fps > 0 else current_frame
                    time_points.append(current_time)
                
                color = self.colormap(idx % 10)
                label = f"Разрез {line_id}"
                y_values = [w * scale for w in self.data[line_id]]
                ax.plot(time_points, y_values, 
                    color=color, label=label, linewidth=2)
        
        ax.set_title('Графики ширины сосудов')
        ax.set_xlabel('Время (секунды)')  # Изменили подпись оси X
        ax.set_ylabel('Ширина (мкм)')
        ax.grid(True, alpha=0.3)
        
        # Добавляем легенду только если есть данные для отображения
        has_data = any(self.data.get(line_id) and self.start_frames.get(line_id) is not None 
                    for line_id in self.data.keys())
        if has_data:
            ax.legend()
        
        self.canvas.draw()

    def set_data_by_ids(self, width_history_dict, start_frames_dict):
        """
        Обновляет данные графика по словарям с line_id как ключами
        width_history_dict: {line_id: [width_history]}
        start_frames_dict: {line_id: start_frame}
        """
        self.data = {line_id: history.copy() if history else [] 
                    for line_id, history in width_history_dict.items()}
        self.start_frames = {line_id: start_frame 
                            for line_id, start_frame in start_frames_dict.items()}
        
        self._update_delete_buttons()
        self.update_plot() 
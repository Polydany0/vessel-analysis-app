# gui/main_window.py
# Основное окно приложения для анализа кровеносных сосудов.
# Отвечает за инициализацию интерфейса, обработку событий, запуск приложения.
# Использует VideoDisplayWidget и ControlsPanel для отображения видео и управления параметрами.

import sys
import os
from PyQt5.QtWidgets import QApplication, QMainWindow, QHBoxLayout, QVBoxLayout, QWidget, QSplitter
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QIcon
from gui.video_display_widget import VideoDisplayWidget
from gui.controls_panel import ControlsPanel
from gui.plot_panel import PlotPanel

class VesselAnalysisMainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Анализ кровеносных сосудов")
        self.setMinimumSize(1066, 800)
        icon_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'images', 'computer_97202.ico'))
        if os.path.exists(icon_path):
            self.setWindowIcon(QIcon(icon_path))
        # Основной виджет и компоновка
        main_widget = QWidget()
        main_vlayout = QVBoxLayout()
        main_widget.setLayout(main_vlayout)
        self.setCentralWidget(main_widget)
        
        # Горизонтальный сплитер: видео/график (слева) + панель управления (справа)
        main_splitter = QSplitter(Qt.Horizontal)
        
        # Сплитер для разделения видео и графика (вертикальный)
        video_plot_splitter = QSplitter(Qt.Vertical)
        
        # Виджет отображения видео
        self.video_display = VideoDisplayWidget(self)
        
        # Создаем панель графиков
        self.plot_panel = PlotPanel(self)
        
        # --- ВАЖНО: Устанавливаем двустороннюю связь между компонентами ---
        self.video_display.set_plot_panel(self.plot_panel)
        self.plot_panel.set_video_display(self.video_display)
        # --- КОНЕЦ ВАЖНОЙ ЧАСТИ ---
        
        # Настройка вертикального сплитера с видимыми разделителями
        video_plot_splitter.addWidget(self.video_display)
        video_plot_splitter.addWidget(self.plot_panel)
        video_plot_splitter.setSizes([600, 200])  # Начальные размеры
        video_plot_splitter.setChildrenCollapsible(False)  # Не позволяем полностью скрыть панели
        # Стиль разделителя
        video_plot_splitter.setStyleSheet("""
            QSplitter::handle:vertical {
                background-color: #d0d0d0;
                height: 4px;
                border: 1px solid #a0a0a0;
                border-radius: 2px;
            }
            QSplitter::handle:vertical:hover {
                background-color: #b0b0b0;
            }
        """)
        
        # Панель управления (передаем ссылку на self для доступа к video_display)
        self.controls_panel = ControlsPanel(self)
        
        # Настройка горизонтального сплитера с видимыми разделителями
        main_splitter.addWidget(video_plot_splitter)
        main_splitter.addWidget(self.controls_panel)
        main_splitter.setSizes([800, 266])  # Начальные размеры (примерно 3:1)
        main_splitter.setChildrenCollapsible(False)  # Не позволяем полностью скрыть панели
        # Стиль разделителя
        main_splitter.setStyleSheet("""
            QSplitter::handle:horizontal {
                background-color: #d0d0d0;
                width: 4px;
                border: 1px solid #a0a0a0;
                border-radius: 2px;
            }
            QSplitter::handle:horizontal:hover {
                background-color: #b0b0b0;
            }
        """)
        
        main_vlayout.addWidget(main_splitter)
        self.show()

# Точка входа для запуска GUI

def run_gui():
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID('VesselAnalysisApp')
    except Exception:
        pass
    app = QApplication(sys.argv)
    icon_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'images', 'computer_97202.ico'))
    if os.path.exists(icon_path):
        app.setWindowIcon(QIcon(icon_path))
    window = VesselAnalysisMainWindow()
    sys.exit(app.exec_())

if __name__ == "__main__":
    run_gui()
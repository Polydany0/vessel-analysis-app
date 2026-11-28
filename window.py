import tkinter as tk
from tkinter import filedialog
import sys

# Модуль для выбора видеофайла с помощью диалога (tkinter).
# Используется для выбора видео перед анализом сосудов.

# Установка кодировки для консоли Windows
if sys.platform.startswith('win'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

def select_and_crop_video():
    """Выбор видео файла"""
    root = tk.Tk()
    root.withdraw()  # Скрываем основное окно
    
    # Открываем диалог выбора файла
    video_path = filedialog.askopenfilename(
        title="Выберите видео файл",
        filetypes=[
            ("Видео файлы", "*.mp4 *.avi *.mov"),
            ("Все файлы", "*.*")
        ]
    )
    
    return video_path

# Запуск программы
if __name__ == "__main__":
    root = tk.Tk()
    root.withdraw()
    select_and_crop_video()
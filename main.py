# main.py
# Главная точка входа в приложение для анализа кровеносных сосудов.
# Запускает графический интерфейс пользователя (GUI) и обеспечивает обработку критических ошибок.
import os
import traceback
import sys
from gui.main_window import run_gui

# Установка кодировки для консоли Windows
if sys.platform.startswith('win'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

# Проверка существования папок
os.makedirs("video", exist_ok=True)
os.makedirs("output", exist_ok=True)

def main():
    try:
        # Используем GUI вместо консольного интерфейса
        run_gui()
    except Exception as e:
        print(f"\nКритическая ошибка: {str(e)}")
        traceback.print_exc()

if __name__ == "__main__":
    main()
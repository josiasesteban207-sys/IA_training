"""Run with: python -m desktop.main"""
from __future__ import annotations
import sys
from PySide6.QtWidgets import QApplication
from desktop.ui.main_window import MainWindow

def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("AI_TRAINER")
    app.setOrganizationName("AI_TRAINER")
    window = MainWindow()
    window.show()
    return app.exec()

if __name__ == "__main__":
    raise SystemExit(main())

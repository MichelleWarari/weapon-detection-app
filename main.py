#!/usr/bin/env python3
"""
main.py
-------
Entry point for the Weapon Detection desktop application.

Run with:
    python main.py

Requires a custom-trained YOLOv8 weapon-detection checkpoint (.pt) —
see README.md for where to get or train one. Load it from the app via
File → Load Model… after launching.
"""

import sys
import logging

from PyQt5.QtWidgets import QApplication
from PyQt5.QtCore import Qt

from gui.main_window import MainWindow

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

DARK_STYLESHEET = """
QMainWindow, QWidget { background-color: #2b2b2b; color: #e0e0e0; }
QPushButton {
    background-color: #3c8ce7; color: white; border: none;
    padding: 6px 14px; border-radius: 4px; font-weight: 600;
}
QPushButton:hover { background-color: #559bea; }
QPushButton:disabled { background-color: #555; color: #999; }
QGroupBox {
    border: 1px solid #444; border-radius: 6px; margin-top: 8px; padding-top: 10px;
    font-weight: 600;
}
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; }
QTabWidget::pane { border: 1px solid #444; }
QTabBar::tab { background: #333; padding: 8px 16px; color: #ccc; }
QTabBar::tab:selected { background: #3c8ce7; color: white; }
QTableWidget { background-color: #232323; gridline-color: #444; }
QHeaderView::section { background-color: #333; color: #ddd; padding: 4px; border: none; }
QLineEdit, QSpinBox { background: #1e1e1e; border: 1px solid #444; padding: 4px; color: #eee; }
QProgressBar { border: 1px solid #444; border-radius: 4px; text-align: center; }
QProgressBar::chunk { background-color: #3c8ce7; }
"""


def main():
    app = QApplication(sys.argv)
    app.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    app.setStyleSheet(DARK_STYLESHEET)

    window = MainWindow()
    window.show()

    sys.exit(app.exec_())


if __name__ == "__main__":
    main()

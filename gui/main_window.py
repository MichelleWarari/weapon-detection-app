"""
gui/main_window.py
-------------------
Top-level QMainWindow: menu bar (load model, about), status bar (device /
model info), and the tabbed interface for the four input sources.
"""

from PyQt5.QtWidgets import (
    QMainWindow, QTabWidget, QAction, QFileDialog, QMessageBox, QLabel,
    QWidget, QVBoxLayout,
)
from PyQt5.QtCore import Qt

from detector import WeaponDetector
from gui.image_tab import ImageTab
from gui.video_tab import VideoTab
from gui.webcam_tab import WebcamTab
from gui.url_tab import UrlTab

APP_TITLE = "Weapon Detection System"


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_TITLE)
        self.resize(1180, 760)

        self.detector = WeaponDetector()  # no model loaded yet

        self._build_menu()
        self._build_tabs()
        self._build_status_bar()

    # ------------------------------------------------------------------ #
    def _build_menu(self):
        menu = self.menuBar()

        file_menu = menu.addMenu("&File")

        load_model_action = QAction("Load Model…", self)
        load_model_action.triggered.connect(self.load_model_dialog)
        file_menu.addAction(load_model_action)

        file_menu.addSeparator()

        exit_action = QAction("Exit", self)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        help_menu = menu.addMenu("&Help")
        about_action = QAction("About", self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)

    def _build_tabs(self):
        self.tabs = QTabWidget()
        self.image_tab = ImageTab(self.detector)
        self.video_tab = VideoTab(self.detector)
        self.webcam_tab = WebcamTab(self.detector)
        self.url_tab = UrlTab(self.detector)

        self.tabs.addTab(self.image_tab, "Image")
        self.tabs.addTab(self.video_tab, "Video File")
        self.tabs.addTab(self.webcam_tab, "Webcam")
        self.tabs.addTab(self.url_tab, "URL")

        self.setCentralWidget(self.tabs)

    def _build_status_bar(self):
        self.status_label = QLabel(self._status_text())
        self.statusBar().addPermanentWidget(self.status_label)
        self.statusBar().showMessage("Ready. Load a model to begin (File → Load Model…).")

    def _status_text(self) -> str:
        model_name = self.detector.model_path or "none"
        return f"Model: {model_name}   |   Device: {self.detector.device}"

    # ------------------------------------------------------------------ #
    def load_model_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select YOLOv8 weapon-detection checkpoint",
                                               "", "PyTorch Weights (*.pt)")
        if not path:
            return
        try:
            self.detector.load_model(path)
            self.status_label.setText(self._status_text())
            self.statusBar().showMessage(
                f"Model loaded: {len(self.detector.class_names)} classes "
                f"({', '.join(self.detector.class_names[:6])}"
                f"{'…' if len(self.detector.class_names) > 6 else ''})", 8000)
        except Exception as exc:
            QMessageBox.critical(self, "Failed to load model", str(exc))

    def show_about(self):
        QMessageBox.information(
            self, "About",
            f"{APP_TITLE}\n\n"
            "Real-time weapon detection using YOLOv8, OpenCV, and PyQt5.\n\n"
            "NOTE: this app requires a custom-trained weapon-detection\n"
            "checkpoint (.pt). Stock YOLOv8 COCO weights do not include\n"
            "weapon classes. Use File → Load Model… to point at your\n"
            "trained weights.\n\n"
            "Intended for physical security, surveillance, and safety\n"
            "screening use cases."
        )

    def closeEvent(self, event):
        # Make sure any running background workers are stopped cleanly.
        for tab in (self.video_tab, self.webcam_tab):
            worker = getattr(tab, "worker", None)
            if worker is not None and worker.isRunning():
                worker.stop()
                worker.wait(2000)
        url_worker = getattr(self.url_tab, "stream_worker", None)
        if url_worker is not None and url_worker.isRunning():
            url_worker.stop()
            url_worker.wait(2000)
        event.accept()

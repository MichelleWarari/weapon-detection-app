"""
gui/url_tab.py
---------------
Tab for fetching an image or video from a URL and running detection on it.
Downloads to a temp file, then reuses the same single-image / video-stream
detection paths as the other tabs.
"""

import os
import tempfile
import time
from urllib.parse import urlparse

import requests
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QLineEdit,
    QMessageBox, QFileDialog, QApplication, QProgressBar,
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal

from gui.confidence_slider import ConfidenceSlider
from gui.stats_panel import StatsPanel
from gui.workers import StreamWorker
from gui.qt_helpers import cv_frame_to_pixmap
from utils.export import (
    detections_to_records, export_csv, export_json, records_to_clipboard_text,
    save_annotated_image,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


class DownloadWorker(QThread):
    done = pyqtSignal(str)   # local file path
    error = pyqtSignal(str)

    def __init__(self, url: str, parent=None):
        super().__init__(parent)
        self.url = url

    def run(self):
        try:
            resp = requests.get(self.url, stream=True, timeout=20)
            resp.raise_for_status()

            content_type = resp.headers.get("Content-Type", "")
            ext = os.path.splitext(urlparse(self.url).path)[1].lower()
            if not ext:
                if "video" in content_type:
                    ext = ".mp4"
                else:
                    ext = ".jpg"

            fd, tmp_path = tempfile.mkstemp(suffix=ext)
            with os.fdopen(fd, "wb") as f:
                for chunk in resp.iter_content(chunk_size=8192):
                    f.write(chunk)
            self.done.emit(tmp_path)
        except Exception as exc:
            self.error.emit(str(exc))


class UrlTab(QWidget):
    def __init__(self, detector, parent=None):
        super().__init__(parent)
        self.detector = detector
        self.download_worker = None
        self.stream_worker = None
        self.local_path = None
        self.all_records = []

        root = QHBoxLayout(self)
        left = QVBoxLayout()

        url_row = QHBoxLayout()
        url_row.addWidget(QLabel("URL:"))
        self.url_edit = QLineEdit()
        self.url_edit.setPlaceholderText("https://example.com/photo.jpg or .../clip.mp4")
        url_row.addWidget(self.url_edit, stretch=1)
        self.fetch_btn = QPushButton("Fetch && Detect")
        self.fetch_btn.clicked.connect(self.fetch_and_detect)
        url_row.addWidget(self.fetch_btn)
        left.addLayout(url_row)

        self.conf_slider = ConfidenceSlider(0.40)
        left.addWidget(self.conf_slider)

        self.progress = QProgressBar()
        self.progress.setRange(0, 0)  # indeterminate, shown only while downloading
        self.progress.setVisible(False)
        left.addWidget(self.progress)

        self.preview = QLabel("Enter a direct image or video URL above.")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumSize(480, 360)
        self.preview.setStyleSheet("background:#1e1e1e; color:#aaa; border:1px solid #333;")
        left.addWidget(self.preview, stretch=1)

        export_row = QHBoxLayout()
        self.save_btn = QPushButton("Save Annotated")
        self.save_btn.setEnabled(False)
        self.save_btn.clicked.connect(self.save_result)
        self.export_csv_btn = QPushButton("Export CSV")
        self.export_csv_btn.clicked.connect(lambda: self.export_report("csv"))
        self.export_json_btn = QPushButton("Export JSON")
        self.export_json_btn.clicked.connect(lambda: self.export_report("json"))
        self.copy_btn = QPushButton("Copy Results")
        self.copy_btn.clicked.connect(self.copy_results)
        export_row.addWidget(self.save_btn)
        export_row.addWidget(self.export_csv_btn)
        export_row.addWidget(self.export_json_btn)
        export_row.addWidget(self.copy_btn)
        left.addLayout(export_row)

        root.addLayout(left, stretch=3)

        right = QVBoxLayout()
        self.stats_panel = StatsPanel()
        right.addWidget(self.stats_panel)
        right.addStretch(1)
        root.addLayout(right, stretch=2)

        self.last_annotated_frame = None

    # ------------------------------------------------------------------ #
    def fetch_and_detect(self):
        url = self.url_edit.text().strip()
        if not url:
            return
        if not self.detector.is_ready():
            QMessageBox.warning(self, "No model loaded",
                                 "Please load a weapon-detection model first "
                                 "(File → Load Model…).")
            return

        self.fetch_btn.setEnabled(False)
        self.progress.setVisible(True)
        self.all_records = []
        self.stats_panel.reset()

        self.download_worker = DownloadWorker(url)
        self.download_worker.done.connect(self.on_downloaded)
        self.download_worker.error.connect(self.on_download_error)
        self.download_worker.start()

    def on_download_error(self, message):
        self.progress.setVisible(False)
        self.fetch_btn.setEnabled(True)
        QMessageBox.warning(self, "Download failed", message)

    def on_downloaded(self, local_path):
        self.progress.setVisible(False)
        self.fetch_btn.setEnabled(True)
        self.local_path = local_path
        ext = os.path.splitext(local_path)[1].lower()

        if ext in IMAGE_EXTS:
            import cv2
            frame = cv2.imread(local_path)
            if frame is None:
                QMessageBox.warning(self, "Error", "Downloaded file is not a readable image.")
                return
            result = self.detector.detect(frame, conf_threshold=self.conf_slider.value())
            self.last_annotated_frame = result.annotated_frame
            pixmap = cv_frame_to_pixmap(result.annotated_frame, target_size=(self.preview.width(), self.preview.height()))
            self.preview.setPixmap(pixmap)
            self.stats_panel.update_from_result(result)
            self.all_records.extend(detections_to_records(self.url_edit.text(), time.time(), result.detections))
            self.save_btn.setEnabled(True)

        elif ext in VIDEO_EXTS:
            self.stream_worker = StreamWorker(self.detector, local_path, self.conf_slider.value())
            self.stream_worker.frame_ready.connect(self.on_frame)
            self.stream_worker.finished_stream.connect(lambda: self.fetch_btn.setEnabled(True))
            self.stream_worker.error.connect(lambda m: QMessageBox.warning(self, "Detection error", m))
            self.stream_worker.start()
        else:
            QMessageBox.warning(self, "Unsupported file",
                                 f"Could not determine whether the URL points to an image or video "
                                 f"(extension: {ext or 'none'}).")

    def on_frame(self, annotated_frame, result, fps):
        self.last_annotated_frame = annotated_frame
        pixmap = cv_frame_to_pixmap(annotated_frame, target_size=(self.preview.width(), self.preview.height()))
        self.preview.setPixmap(pixmap)
        self.stats_panel.update_from_result(result, fps=fps)
        if result.count:
            self.all_records.extend(detections_to_records(self.url_edit.text(), time.time(), result.detections))
        self.save_btn.setEnabled(True)

    def save_result(self):
        if self.last_annotated_frame is None:
            return
        out_path, _ = QFileDialog.getSaveFileName(self, "Save annotated frame",
                                                    "url_annotated.jpg", "JPEG (*.jpg)")
        if out_path:
            save_annotated_image(self.last_annotated_frame, out_path)
            QMessageBox.information(self, "Saved", f"Saved to:\n{out_path}")

    def export_report(self, fmt: str):
        if not self.all_records:
            QMessageBox.information(self, "No results", "Fetch and run detection first.")
            return
        default_name = f"weapon_report.{fmt}"
        out_path, _ = QFileDialog.getSaveFileName(self, "Export report", default_name)
        if not out_path:
            return
        if fmt == "csv":
            export_csv(self.all_records, out_path)
        else:
            export_json(self.all_records, out_path, meta={"source_type": "url", "url": self.url_edit.text()})
        QMessageBox.information(self, "Exported", f"Report saved to:\n{out_path}")

    def copy_results(self):
        text = records_to_clipboard_text(self.all_records)
        QApplication.clipboard().setText(text)
        QMessageBox.information(self, "Copied", "Results copied to clipboard.")

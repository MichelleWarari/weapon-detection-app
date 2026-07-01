"""
gui/image_tab.py
-----------------
Tab for detecting weapons in one or more still images (batch supported).
"""

import os
import time
from pathlib import Path

from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QFileDialog,
    QListWidget, QProgressBar, QSplitter, QMessageBox, QApplication,
)
from PyQt5.QtCore import Qt

from gui.confidence_slider import ConfidenceSlider
from gui.stats_panel import StatsPanel
from gui.workers import ImageBatchWorker
from gui.qt_helpers import cv_frame_to_pixmap
from utils.export import (
    detections_to_records, export_csv, export_json, save_annotated_image, ensure_dir,
)

IMAGE_EXTS = "Images (*.jpg *.jpeg *.png *.bmp)"


class ImageTab(QWidget):
    def __init__(self, detector, parent=None):
        super().__init__(parent)
        self.detector = detector
        self.results = {}  # path -> DetectionResult
        self.worker = None

        root = QHBoxLayout(self)

        # ---- left: controls + preview -----------------------------------
        left = QVBoxLayout()

        btn_row = QHBoxLayout()
        self.load_btn = QPushButton("Load Image(s)…")
        self.load_btn.clicked.connect(self.load_images)
        btn_row.addWidget(self.load_btn)

        self.run_btn = QPushButton("Run Detection")
        self.run_btn.setEnabled(False)
        self.run_btn.clicked.connect(self.run_detection)
        btn_row.addWidget(self.run_btn)

        self.save_btn = QPushButton("Save Annotated")
        self.save_btn.setEnabled(False)
        self.save_btn.clicked.connect(self.save_current)
        btn_row.addWidget(self.save_btn)
        left.addLayout(btn_row)

        self.conf_slider = ConfidenceSlider(0.40)
        left.addWidget(self.conf_slider)

        self.preview = QLabel("Load one or more images to begin.")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumSize(480, 360)
        self.preview.setStyleSheet("background:#1e1e1e; color:#aaa; border:1px solid #333;")
        left.addWidget(self.preview, stretch=1)

        self.progress = QProgressBar()
        self.progress.setValue(0)
        left.addWidget(self.progress)

        export_row = QHBoxLayout()
        self.export_csv_btn = QPushButton("Export CSV")
        self.export_csv_btn.clicked.connect(lambda: self.export_report("csv"))
        self.export_json_btn = QPushButton("Export JSON")
        self.export_json_btn.clicked.connect(lambda: self.export_report("json"))
        self.copy_btn = QPushButton("Copy Results")
        self.copy_btn.clicked.connect(self.copy_results)
        export_row.addWidget(self.export_csv_btn)
        export_row.addWidget(self.export_json_btn)
        export_row.addWidget(self.copy_btn)
        left.addLayout(export_row)

        root.addLayout(left, stretch=3)

        # ---- right: file list + stats ------------------------------------
        right = QVBoxLayout()
        right.addWidget(QLabel("Loaded images:"))
        self.file_list = QListWidget()
        self.file_list.itemClicked.connect(self.show_selected)
        right.addWidget(self.file_list, stretch=1)

        self.stats_panel = StatsPanel()
        right.addWidget(self.stats_panel)

        root.addLayout(right, stretch=2)

        self.image_paths = []

    # ---------------------------------------------------------------- #
    def load_images(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Select image(s)", "", IMAGE_EXTS)
        if not paths:
            return
        self.image_paths = paths
        self.results.clear()
        self.file_list.clear()
        for p in paths:
            self.file_list.addItem(os.path.basename(p))
        self.run_btn.setEnabled(True)
        self.progress.setValue(0)
        self.preview.setText(f"{len(paths)} image(s) loaded. Click 'Run Detection'.")

    def run_detection(self):
        if not self.detector.is_ready():
            QMessageBox.warning(self, "No model loaded",
                                 "Please load a weapon-detection model first "
                                 "(File → Load Model…).")
            return
        if not self.image_paths:
            return

        self.run_btn.setEnabled(False)
        self.load_btn.setEnabled(False)
        self.progress.setValue(0)
        self.stats_panel.reset()

        self.worker = ImageBatchWorker(self.detector, self.image_paths, self.conf_slider.value())
        self.worker.progress.connect(lambda cur, tot: self.progress.setValue(int(cur / tot * 100)))
        self.worker.image_done.connect(self.on_image_done)
        self.worker.error.connect(self.on_image_error)
        self.worker.finished_all.connect(self.on_all_done)
        self.worker.start()

    def on_image_done(self, path, result):
        self.results[path] = result
        self.stats_panel.update_from_result(result)
        # auto-preview the most recently processed image
        pixmap = cv_frame_to_pixmap(result.annotated_frame, target_size=(self.preview.width(), self.preview.height()))
        self.preview.setPixmap(pixmap)

    def on_image_error(self, path, message):
        QMessageBox.warning(self, "Detection error", f"{os.path.basename(path)}:\n{message}")

    def on_all_done(self):
        self.run_btn.setEnabled(True)
        self.load_btn.setEnabled(True)
        self.save_btn.setEnabled(bool(self.results))

    def show_selected(self, item):
        idx = self.file_list.row(item)
        path = self.image_paths[idx]
        if path in self.results:
            frame = self.results[path].annotated_frame
        else:
            import cv2
            frame = cv2.imread(path)
        if frame is not None:
            pixmap = cv_frame_to_pixmap(frame, target_size=(self.preview.width(), self.preview.height()))
            self.preview.setPixmap(pixmap)

    def save_current(self):
        if not self.results:
            return
        out_dir = QFileDialog.getExistingDirectory(self, "Choose output folder")
        if not out_dir:
            return
        ensure_dir(out_dir)
        for path, result in self.results.items():
            stem = Path(path).stem
            out_path = os.path.join(out_dir, f"{stem}_annotated.jpg")
            save_annotated_image(result.annotated_frame, out_path)
        QMessageBox.information(self, "Saved", f"Annotated images saved to:\n{out_dir}")

    def export_report(self, fmt: str):
        if not self.results:
            QMessageBox.information(self, "No results", "Run detection first.")
            return
        records = []
        for path, result in self.results.items():
            records.extend(detections_to_records(path, time.time(), result.detections))

        default_name = f"weapon_report.{fmt}"
        out_path, _ = QFileDialog.getSaveFileName(self, "Export report", default_name)
        if not out_path:
            return
        if fmt == "csv":
            export_csv(records, out_path)
        else:
            export_json(records, out_path, meta={"source_type": "image_batch"})
        QMessageBox.information(self, "Exported", f"Report saved to:\n{out_path}")

    def copy_results(self):
        from utils.export import records_to_clipboard_text
        records = []
        for path, result in self.results.items():
            records.extend(detections_to_records(path, time.time(), result.detections))
        text = records_to_clipboard_text(records)
        QApplication.clipboard().setText(text)
        QMessageBox.information(self, "Copied", "Results copied to clipboard.")

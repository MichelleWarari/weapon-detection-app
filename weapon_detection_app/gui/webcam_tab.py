"""
gui/webcam_tab.py
------------------
Tab for real-time detection over a live webcam feed.
"""

import os
import time

from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QSpinBox,
    QMessageBox, QFileDialog, QApplication,
)
from PyQt5.QtCore import Qt

from gui.confidence_slider import ConfidenceSlider
from gui.stats_panel import StatsPanel
from gui.workers import StreamWorker
from gui.qt_helpers import cv_frame_to_pixmap
from utils.export import (
    detections_to_records, export_csv, export_json, records_to_clipboard_text, save_annotated_image,
)


class WebcamTab(QWidget):
    def __init__(self, detector, parent=None):
        super().__init__(parent)
        self.detector = detector
        self.worker = None
        self.last_frame = None
        self.all_records = []

        root = QHBoxLayout(self)
        left = QVBoxLayout()

        btn_row = QHBoxLayout()
        btn_row.addWidget(QLabel("Camera index:"))
        self.cam_index = QSpinBox()
        self.cam_index.setRange(0, 10)
        btn_row.addWidget(self.cam_index)

        self.start_btn = QPushButton("Start Webcam")
        self.start_btn.clicked.connect(self.start_webcam)
        btn_row.addWidget(self.start_btn)

        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop_webcam)
        btn_row.addWidget(self.stop_btn)

        self.snapshot_btn = QPushButton("Screenshot")
        self.snapshot_btn.setEnabled(False)
        self.snapshot_btn.clicked.connect(self.take_screenshot)
        btn_row.addWidget(self.snapshot_btn)
        left.addLayout(btn_row)

        self.conf_slider = ConfidenceSlider(0.40)
        left.addWidget(self.conf_slider)

        self.preview = QLabel("Click 'Start Webcam' to begin live detection.")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumSize(480, 360)
        self.preview.setStyleSheet("background:#1e1e1e; color:#aaa; border:1px solid #333;")
        left.addWidget(self.preview, stretch=1)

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

        right = QVBoxLayout()
        self.stats_panel = StatsPanel()
        right.addWidget(self.stats_panel)
        right.addStretch(1)
        root.addLayout(right, stretch=2)

    # ------------------------------------------------------------------ #
    def start_webcam(self):
        if not self.detector.is_ready():
            QMessageBox.warning(self, "No model loaded",
                                 "Please load a weapon-detection model first "
                                 "(File → Load Model…).")
            return

        self.all_records = []
        self.stats_panel.reset()
        self.worker = StreamWorker(self.detector, self.cam_index.value(), self.conf_slider.value())
        self.worker.frame_ready.connect(self.on_frame)
        self.worker.finished_stream.connect(self.on_finished)
        self.worker.error.connect(self.on_error)
        self.conf_slider.valueChanged.connect(self.worker.set_conf)
        self.worker.start()

        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.snapshot_btn.setEnabled(True)

    def stop_webcam(self):
        if self.worker is not None:
            self.worker.stop()

    def on_frame(self, annotated_frame, result, fps):
        self.last_frame = annotated_frame
        pixmap = cv_frame_to_pixmap(annotated_frame, target_size=(self.preview.width(), self.preview.height()))
        self.preview.setPixmap(pixmap)
        self.stats_panel.update_from_result(result, fps=fps)
        if result.count:
            self.all_records.extend(detections_to_records("webcam", time.time(), result.detections))

    def on_finished(self):
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.snapshot_btn.setEnabled(False)

    def on_error(self, message):
        QMessageBox.warning(self, "Webcam error", message)
        self.stop_webcam()

    def take_screenshot(self):
        if self.last_frame is None:
            return
        out_path, _ = QFileDialog.getSaveFileName(self, "Save screenshot",
                                                    f"webcam_snapshot_{int(time.time())}.jpg",
                                                    "JPEG (*.jpg)")
        if out_path:
            save_annotated_image(self.last_frame, out_path)
            QMessageBox.information(self, "Saved", f"Screenshot saved to:\n{out_path}")

    def export_report(self, fmt: str):
        if not self.all_records:
            QMessageBox.information(self, "No results", "No detections captured yet.")
            return
        default_name = f"weapon_report.{fmt}"
        out_path, _ = QFileDialog.getSaveFileName(self, "Export report", default_name)
        if not out_path:
            return
        if fmt == "csv":
            export_csv(self.all_records, out_path)
        else:
            export_json(self.all_records, out_path, meta={"source_type": "webcam"})
        QMessageBox.information(self, "Exported", f"Report saved to:\n{out_path}")

    def copy_results(self):
        text = records_to_clipboard_text(self.all_records)
        QApplication.clipboard().setText(text)
        QMessageBox.information(self, "Copied", "Results copied to clipboard.")

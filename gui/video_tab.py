"""
gui/video_tab.py
-----------------
Tab for running detection over an uploaded video file (MP4/AVI/MOV),
with a live preview, FPS counter, and the option to save an annotated
output video plus a CSV/JSON detection report.
"""

import os
import time

from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QFileDialog,
    QMessageBox, QCheckBox, QApplication,
)
from PyQt5.QtCore import Qt

from gui.confidence_slider import ConfidenceSlider
from gui.stats_panel import StatsPanel
from gui.workers import StreamWorker
from gui.qt_helpers import cv_frame_to_pixmap
from utils.export import detections_to_records, export_csv, export_json, records_to_clipboard_text

VIDEO_EXTS = "Videos (*.mp4 *.avi *.mov *.mkv)"


class VideoTab(QWidget):
    def __init__(self, detector, parent=None):
        super().__init__(parent)
        self.detector = detector
        self.worker = None
        self.video_path = None
        self.all_records = []

        root = QHBoxLayout(self)
        left = QVBoxLayout()

        btn_row = QHBoxLayout()
        self.load_btn = QPushButton("Load Video…")
        self.load_btn.clicked.connect(self.load_video)
        btn_row.addWidget(self.load_btn)

        self.start_btn = QPushButton("Start")
        self.start_btn.setEnabled(False)
        self.start_btn.clicked.connect(self.start_processing)
        btn_row.addWidget(self.start_btn)

        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop_processing)
        btn_row.addWidget(self.stop_btn)
        left.addLayout(btn_row)

        self.save_video_chk = QCheckBox("Save annotated video output")
        left.addWidget(self.save_video_chk)

        self.conf_slider = ConfidenceSlider(0.40)
        left.addWidget(self.conf_slider)

        self.preview = QLabel("Load a video file to begin.")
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
    def load_video(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select video", "", VIDEO_EXTS)
        if not path:
            return
        self.video_path = path
        self.start_btn.setEnabled(True)
        self.preview.setText(f"Loaded: {os.path.basename(path)}\nClick 'Start' to run detection.")
        self.all_records = []
        self.stats_panel.reset()

    def start_processing(self):
        if not self.detector.is_ready():
            QMessageBox.warning(self, "No model loaded",
                                 "Please load a weapon-detection model first "
                                 "(File → Load Model…).")
            return

        save_path = None
        if self.save_video_chk.isChecked():
            save_path, _ = QFileDialog.getSaveFileName(self, "Save annotated video as", "annotated_output.mp4",
                                                         "MP4 Video (*.mp4)")
            if not save_path:
                save_path = None

        self.all_records = []
        self.stats_panel.reset()
        self.worker = StreamWorker(self.detector, self.video_path, self.conf_slider.value(), save_path=save_path)
        self.worker.frame_ready.connect(self.on_frame)
        self.worker.finished_stream.connect(self.on_finished)
        self.worker.error.connect(self.on_error)
        self.conf_slider.valueChanged.connect(self.worker.set_conf)
        self.worker.start()

        self.start_btn.setEnabled(False)
        self.load_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)

    def stop_processing(self):
        if self.worker is not None:
            self.worker.stop()

    def on_frame(self, annotated_frame, result, fps):
        pixmap = cv_frame_to_pixmap(annotated_frame, target_size=(self.preview.width(), self.preview.height()))
        self.preview.setPixmap(pixmap)
        self.stats_panel.update_from_result(result, fps=fps)
        if result.count:
            self.all_records.extend(detections_to_records(
                os.path.basename(self.video_path), time.time(), result.detections))

    def on_finished(self):
        self.start_btn.setEnabled(True)
        self.load_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.preview.setText(self.preview.text() + "\n\n(Processing finished)")

    def on_error(self, message):
        QMessageBox.warning(self, "Detection error", message)
        self.stop_processing()

    def export_report(self, fmt: str):
        if not self.all_records:
            QMessageBox.information(self, "No results", "Run detection first.")
            return
        default_name = f"weapon_report.{fmt}"
        out_path, _ = QFileDialog.getSaveFileName(self, "Export report", default_name)
        if not out_path:
            return
        if fmt == "csv":
            export_csv(self.all_records, out_path)
        else:
            export_json(self.all_records, out_path, meta={"source_type": "video", "source": self.video_path})
        QMessageBox.information(self, "Exported", f"Report saved to:\n{out_path}")

    def copy_results(self):
        text = records_to_clipboard_text(self.all_records)
        QApplication.clipboard().setText(text)
        QMessageBox.information(self, "Copied", "Results copied to clipboard.")

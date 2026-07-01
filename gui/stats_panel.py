"""
gui/stats_panel.py
-------------------
A small reusable widget that shows running statistics: total detections,
per-class breakdown, and current FPS (for video/webcam tabs).
"""

from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QLabel, QGroupBox, QTableWidget,
    QTableWidgetItem, QHeaderView,
)
from PyQt5.QtCore import Qt


class StatsPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._total = 0
        self._by_class = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        box = QGroupBox("Detection Statistics")
        box_layout = QVBoxLayout(box)

        self.total_label = QLabel("Total detections: 0")
        self.total_label.setStyleSheet("font-weight: 600; font-size: 13px;")
        box_layout.addWidget(self.total_label)

        self.fps_label = QLabel("FPS: --")
        box_layout.addWidget(self.fps_label)

        self.inference_label = QLabel("Inference: -- ms")
        box_layout.addWidget(self.inference_label)

        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Weapon Type", "Count"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        box_layout.addWidget(self.table)

        layout.addWidget(box)

    def reset(self):
        self._total = 0
        self._by_class = {}
        self._refresh_table()
        self.total_label.setText("Total detections: 0")

    def update_from_result(self, result, fps: float | None = None):
        counts = result.counts_by_class()
        for cls_name, n in counts.items():
            self._by_class[cls_name] = self._by_class.get(cls_name, 0) + n
        self._total += result.count

        self.total_label.setText(f"Total detections: {self._total}")
        self.inference_label.setText(f"Inference: {result.inference_ms:.1f} ms")
        if fps is not None:
            self.fps_label.setText(f"FPS: {fps:.1f}")
        self._refresh_table()

    def _refresh_table(self):
        self.table.setRowCount(len(self._by_class))
        for row, (cls_name, count) in enumerate(sorted(self._by_class.items())):
            self.table.setItem(row, 0, QTableWidgetItem(cls_name))
            item = QTableWidgetItem(str(count))
            item.setTextAlignment(Qt.AlignCenter)
            self.table.setItem(row, 1, item)

    @property
    def by_class(self):
        return dict(self._by_class)

    @property
    def total(self):
        return self._total

"""
gui/confidence_slider.py
-------------------------
A labeled slider (0-100%) for adjusting the detection confidence threshold.
"""

from PyQt5.QtWidgets import QWidget, QHBoxLayout, QLabel, QSlider
from PyQt5.QtCore import Qt, pyqtSignal


class ConfidenceSlider(QWidget):
    valueChanged = pyqtSignal(float)

    def __init__(self, initial: float = 0.40, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.title = QLabel("Confidence threshold:")
        layout.addWidget(self.title)

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setMinimum(1)
        self.slider.setMaximum(99)
        self.slider.setValue(int(initial * 100))
        self.slider.valueChanged.connect(self._on_change)
        layout.addWidget(self.slider, stretch=1)

        self.value_label = QLabel(f"{initial * 100:.0f}%")
        self.value_label.setMinimumWidth(42)
        layout.addWidget(self.value_label)

    def _on_change(self, val: int):
        self.value_label.setText(f"{val}%")
        self.valueChanged.emit(val / 100.0)

    def value(self) -> float:
        return self.slider.value() / 100.0

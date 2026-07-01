"""
gui/qt_helpers.py
------------------
Small conversion helpers shared by all tabs.
"""

import cv2
import numpy as np
from PyQt5.QtGui import QImage, QPixmap


def cv_frame_to_pixmap(frame_bgr: np.ndarray, target_size=None) -> QPixmap:
    """Convert an OpenCV BGR frame to a QPixmap, optionally scaled to fit."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    bytes_per_line = ch * w
    qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
    pixmap = QPixmap.fromImage(qimg.copy())  # .copy() detaches from the numpy buffer
    if target_size is not None:
        pixmap = pixmap.scaled(*target_size, aspectRatioMode=1, transformMode=1)
    return pixmap

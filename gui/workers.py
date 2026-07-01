"""
gui/workers.py
---------------
Background QThread workers so detection never blocks the UI thread.

- ImageBatchWorker: runs detection over a list of image files.
- StreamWorker: runs detection over a video file OR a live webcam feed
  (index-based), frame by frame, optionally writing an annotated output
  video to disk.
"""

import time
from typing import List, Optional

import cv2
import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal

from detector import WeaponDetector, DetectionResult


class ImageBatchWorker(QThread):
    progress = pyqtSignal(int, int)                 # (current, total)
    image_done = pyqtSignal(str, object)             # (path, DetectionResult)
    error = pyqtSignal(str, str)                     # (path, message)
    finished_all = pyqtSignal()

    def __init__(self, detector: WeaponDetector, paths: List[str], conf: float, parent=None):
        super().__init__(parent)
        self.detector = detector
        self.paths = paths
        self.conf = conf
        self._abort = False

    def stop(self):
        self._abort = True

    def run(self):
        total = len(self.paths)
        for i, path in enumerate(self.paths, start=1):
            if self._abort:
                break
            try:
                frame = cv2.imread(path)
                if frame is None:
                    raise ValueError("Could not read image (unsupported format or corrupt file)")
                result = self.detector.detect(frame, conf_threshold=self.conf)
                self.image_done.emit(path, result)
            except Exception as exc:
                self.error.emit(path, str(exc))
            self.progress.emit(i, total)
        self.finished_all.emit()


class StreamWorker(QThread):
    """
    Handles both webcam (source=int index) and video file (source=str path)
    playback + detection, frame by frame, in a background thread.
    """
    frame_ready = pyqtSignal(np.ndarray, object, float)   # (annotated_frame, DetectionResult, fps)
    finished_stream = pyqtSignal()
    error = pyqtSignal(str)

    def __init__(self, detector: WeaponDetector, source, conf: float,
                 save_path: Optional[str] = None, parent=None):
        super().__init__(parent)
        self.detector = detector
        self.source = source
        self.conf = conf
        self.save_path = save_path
        self._running = True
        self._writer = None

    def stop(self):
        self._running = False

    def set_conf(self, conf: float):
        self.conf = conf

    def run(self):
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            self.error.emit(f"Could not open source: {self.source}")
            return

        fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480

        if self.save_path:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._writer = cv2.VideoWriter(self.save_path, fourcc, fps_in, (w, h))

        prev_t = time.time()
        try:
            while self._running:
                ok, frame = cap.read()
                if not ok:
                    break

                try:
                    result = self.detector.detect(frame, conf_threshold=self.conf)
                    annotated = result.annotated_frame
                except Exception as exc:
                    self.error.emit(str(exc))
                    break

                now = time.time()
                fps = 1.0 / max(now - prev_t, 1e-6)
                prev_t = now

                if self._writer is not None:
                    self._writer.write(annotated)

                self.frame_ready.emit(annotated, result, fps)
        finally:
            cap.release()
            if self._writer is not None:
                self._writer.release()
            self.finished_stream.emit()

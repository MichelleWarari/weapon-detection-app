"""
detector.py
-----------
Core detection engine. Wraps an Ultralytics YOLOv8 model and exposes a
simple, GUI-agnostic API for running inference on a single frame/image.

IMPORTANT — MODEL WEIGHTS:
Stock YOLOv8 checkpoints (yolov8n.pt, yolov8s.pt, etc.) are trained on the
80-class COCO dataset, which does NOT include weapon-specific classes such
as "handgun", "rifle", or "knife". To actually detect weapons you must
supply a custom-trained checkpoint (a "best.pt" file) trained on a weapons
dataset, and point MODEL_PATH (below, or via the GUI's "Load Model" button)
at it.

Good starting points for training/obtaining such a model:
  - Roboflow Universe weapon-detection datasets (search "weapon detection"
    or "gun knife detection") — many come with ready-to-use YOLOv8 labels.
  - Train your own with:
        yolo detect train data=weapons.yaml model=yolov8n.pt epochs=100
  - Use `ultralytics` HUB or your own labeled dataset if you have one.

This module will happily load whatever .pt checkpoint you give it; it just
reads class names from the model itself (model.names), so it adapts
automatically to however many weapon classes your model was trained on.
"""

from __future__ import annotations

import time
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np
import cv2

logger = logging.getLogger(__name__)

# Fallback demo classes used only if no model is loaded yet (so the UI has
# something sensible to show before the user points to a real checkpoint).
PLACEHOLDER_CLASSES = ["handgun", "rifle", "knife", "weapon"]


@dataclass
class Detection:
    class_id: int
    class_name: str
    confidence: float
    box_xyxy: tuple  # (x1, y1, x2, y2) in pixel coords


@dataclass
class DetectionResult:
    annotated_frame: np.ndarray
    detections: List[Detection] = field(default_factory=list)
    inference_ms: float = 0.0

    @property
    def count(self) -> int:
        return len(self.detections)

    def counts_by_class(self) -> dict:
        out = {}
        for d in self.detections:
            out[d.class_name] = out.get(d.class_name, 0) + 1
        return out


# A small, deterministic color palette for bounding boxes (BGR for OpenCV).
_PALETTE = [
    (0, 0, 255),    # red
    (0, 140, 255),  # orange
    (0, 215, 255),  # gold
    (255, 0, 255),  # magenta
    (255, 128, 0),  # blue-ish
    (0, 255, 0),    # green
]


def _color_for_class(class_id: int):
    return _PALETTE[class_id % len(_PALETTE)]


class WeaponDetector:
    """
    Thin wrapper around an Ultralytics YOLO model.

    Usage:
        det = WeaponDetector()
        det.load_model("models/best.pt")     # your custom-trained weights
        result = det.detect(frame, conf_threshold=0.4)
    """

    def __init__(self, model_path: Optional[str] = None, device: Optional[str] = None):
        self.model = None
        self.model_path: Optional[str] = None
        self.device = device or self._select_device()
        self.class_names: List[str] = list(PLACEHOLDER_CLASSES)

        if model_path:
            self.load_model(model_path)

    # ------------------------------------------------------------------ #
    # Model / device management
    # ------------------------------------------------------------------ #
    @staticmethod
    def _select_device() -> str:
        try:
            import torch
            if torch.cuda.is_available():
                return "cuda:0"
        except ImportError:
            pass
        return "cpu"

    def load_model(self, model_path: str) -> None:
        """Load (or reload) a YOLOv8 .pt checkpoint."""
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"Model checkpoint not found: {model_path}")

        from ultralytics import YOLO  # imported lazily so the GUI can start
        logger.info("Loading model from %s on device %s", model_path, self.device)
        self.model = YOLO(str(path))
        try:
            self.model.to(self.device)
        except Exception as exc:  # pragma: no cover - device edge cases
            logger.warning("Could not move model to %s (%s); staying on CPU", self.device, exc)
            self.device = "cpu"

        self.model_path = str(path)
        # Pull class names straight from the checkpoint so the UI reflects
        # whatever the model was actually trained on.
        names = self.model.names
        if isinstance(names, dict):
            self.class_names = [names[k] for k in sorted(names.keys())]
        else:
            self.class_names = list(names)

    def is_ready(self) -> bool:
        return self.model is not None

    def set_device(self, device: str) -> None:
        self.device = device
        if self.model is not None:
            self.model.to(device)

    # ------------------------------------------------------------------ #
    # Inference
    # ------------------------------------------------------------------ #
    def detect(self, frame: np.ndarray, conf_threshold: float = 0.4,
               iou_threshold: float = 0.45, draw: bool = True) -> DetectionResult:
        """
        Run detection on a single BGR frame (as produced by OpenCV).

        Returns a DetectionResult with an annotated copy of the frame and
        a structured list of Detection objects.
        """
        if self.model is None:
            raise RuntimeError(
                "No model loaded. Call load_model() with a path to a "
                "weapon-detection YOLOv8 checkpoint (.pt) first."
            )

        t0 = time.time()
        results = self.model.predict(
            source=frame,
            conf=conf_threshold,
            iou=iou_threshold,
            device=self.device,
            verbose=False,
        )
        inference_ms = (time.time() - t0) * 1000.0

        r = results[0]
        detections: List[Detection] = []
        annotated = frame.copy() if draw else frame

        if r.boxes is not None:
            for box in r.boxes:
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                cls_name = self.class_names[cls_id] if cls_id < len(self.class_names) else str(cls_id)

                detections.append(Detection(
                    class_id=cls_id,
                    class_name=cls_name,
                    confidence=conf,
                    box_xyxy=(x1, y1, x2, y2),
                ))

                if draw:
                    self._draw_box(annotated, (x1, y1, x2, y2), cls_name, conf, cls_id)

        return DetectionResult(annotated_frame=annotated, detections=detections, inference_ms=inference_ms)

    @staticmethod
    def _draw_box(frame: np.ndarray, box, label: str, conf: float, cls_id: int) -> None:
        x1, y1, x2, y2 = [int(v) for v in box]
        color = _color_for_class(cls_id)
        thickness = 2
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        text = f"{label} {conf * 100:.1f}%"
        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        top = max(y1 - th - baseline - 4, 0)
        cv2.rectangle(frame, (x1, top), (x1 + tw + 6, top + th + baseline + 4), color, -1)
        cv2.putText(frame, text, (x1 + 3, top + th + 1),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

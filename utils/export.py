"""
utils/export.py
----------------
Helpers for turning a session's worth of detections into shareable output:
CSV / JSON reports, saved annotated media, and clipboard text.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import List, Dict, Any

import cv2
import numpy as np

from detector import Detection


def detections_to_records(source: str, timestamp: float, detections: List[Detection]) -> List[Dict[str, Any]]:
    """Flatten Detection objects into plain dict rows for CSV/JSON export."""
    records = []
    for d in detections:
        x1, y1, x2, y2 = d.box_xyxy
        records.append({
            "source": source,
            "timestamp": timestamp,
            "class_name": d.class_name,
            "confidence": round(d.confidence, 4),
            "x1": round(x1, 1),
            "y1": round(y1, 1),
            "x2": round(x2, 1),
            "y2": round(y2, 1),
        })
    return records


def export_csv(records: List[Dict[str, Any]], out_path: str) -> str:
    out_path = str(out_path)
    if not records:
        # still write an empty file with headers so the user gets feedback
        fieldnames = ["source", "timestamp", "class_name", "confidence", "x1", "y1", "x2", "y2"]
    else:
        fieldnames = list(records[0].keys())

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in records:
            writer.writerow(row)
    return out_path


def export_json(records: List[Dict[str, Any]], out_path: str, meta: Dict[str, Any] | None = None) -> str:
    out_path = str(out_path)
    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "meta": meta or {},
        "detections": records,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return out_path


def save_annotated_image(frame_bgr: np.ndarray, out_path: str) -> str:
    out_path = str(out_path)
    cv2.imwrite(out_path, frame_bgr)
    return out_path


def records_to_clipboard_text(records: List[Dict[str, Any]]) -> str:
    if not records:
        return "No detections."
    lines = ["source\ttimestamp\tclass_name\tconfidence\tx1\ty1\tx2\ty2"]
    for r in records:
        lines.append(
            f"{r['source']}\t{r['timestamp']}\t{r['class_name']}\t"
            f"{r['confidence']}\t{r['x1']}\t{r['y1']}\t{r['x2']}\t{r['y2']}"
        )
    return "\n".join(lines)


def ensure_dir(path: str) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p

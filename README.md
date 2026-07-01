# Weapon Detection System

A PyQt5 desktop application for detecting weapons (handguns, rifles, knives,
etc.) in images, video files, uploaded URLs, and live webcam feeds, using a
YOLOv8 object-detection backend.

Built for physical-security / safety-screening use cases (e.g. venue
entrances, school safety pilots, retail loss prevention research).

---

## ⚠️ You must supply a weapon-detection model

Stock YOLOv8 checkpoints (`yolov8n.pt`, `yolov8s.pt`, …) are trained on the
80-class **COCO** dataset, which has no weapon classes. This app does not
ship a weapons model — you need to load your own custom-trained `.pt`
checkpoint via **File → Load Model…** before detection will work.

Where to get one:
- **Roboflow Universe** — search "weapon detection", "gun knife detection",
  etc. Many public datasets come pre-labeled in YOLO format with usable
  pretrained weights you can download directly.
- **Train your own** on a labeled dataset:
  ```bash
  pip install ultralytics
  yolo detect train data=weapons.yaml model=yolov8n.pt epochs=100 imgsz=640
  ```
  This produces `runs/detect/train/weights/best.pt` — load that file in the app.

The app reads class names directly from whatever checkpoint you load
(`model.names`), so it automatically adapts to however many weapon
categories your model was trained on (handgun, rifle, shotgun, knife, etc.).

---

## Features

- **Inputs:** still images (JPG/PNG/BMP, single or batch), video files
  (MP4/AVI/MOV/MKV), live webcam, and direct image/video URLs.
- **Detection:** bounding boxes, per-class confidence scores, adjustable
  confidence threshold slider (applies live to webcam/video streams too).
- **GPU acceleration:** automatically uses CUDA if `torch.cuda.is_available()`,
  otherwise falls back to CPU.
- **Batch processing:** load and process many images at once with a progress bar.
- **Live stats panel:** running total detections, per-class counts, FPS,
  and per-frame inference time.
- **Output:** save annotated images/video, export CSV/JSON detection
  reports, take webcam screenshots, copy results to clipboard.

---

## Installation

```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

For GPU acceleration, install a CUDA-enabled PyTorch build first (see
https://pytorch.org/get-started/locally/ for the right command for your
CUDA version), then install the rest of `requirements.txt`.

## Running

```bash
python main.py
```

1. **File → Load Model…** and select your trained weapon-detection `.pt` checkpoint.
2. Pick a tab: **Image**, **Video File**, **Webcam**, or **URL**.
3. Adjust the confidence threshold slider as needed.
4. Run detection, then save annotated output and/or export a CSV/JSON report.

---

## Project structure

```
weapon_detection_app/
├── main.py                  # App entry point (dark theme, launches MainWindow)
├── detector.py               # WeaponDetector: YOLOv8 wrapper, drawing, inference
├── requirements.txt
├── gui/
│   ├── main_window.py         # QMainWindow, menu bar, tab container
│   ├── image_tab.py           # Image / batch image detection tab
│   ├── video_tab.py           # Video file detection tab
│   ├── webcam_tab.py          # Live webcam detection tab
│   ├── url_tab.py             # URL image/video fetch + detection tab
│   ├── workers.py             # QThread workers (ImageBatchWorker, StreamWorker)
│   ├── stats_panel.py         # Shared detection-stats widget
│   ├── confidence_slider.py   # Shared confidence-threshold slider widget
│   └── qt_helpers.py          # OpenCV frame -> QPixmap conversion
└── utils/
    └── export.py              # CSV/JSON export, clipboard text, image saving
```

## Notes on responsible use

Weapon-detection systems are safety tools, not infallible ones — false
positives/negatives are possible, especially with an under-trained or
poorly-labeled model. Treat detections as an alert for human review, not an
automated enforcement trigger, and validate accuracy on your own footage
before deploying in any real security context.

# Pedestrian Detection — YOLOv5 + OpenCV

Real-time pedestrian detection and tracking on images and video streams.

## Features
- **YOLOv5** inference via `torch.hub` (no manual weight download)
- **Bounding boxes** with confidence score labels
- **Centroid tracker** for persistent pedestrian IDs across frames
- **Motion trails** per tracked person
- **FPS meter** and pedestrian count overlay
- Works on **webcam**, **video files**, and **still images**

---

## Project Structure

```
pedestrian_detection/
├── main.py                  ← Entry point (CLI)
├── requirements.txt
├── src/
│   ├── detector.py          ← Core detection + tracking pipeline
│   ├── tracker.py           ← Standalone centroid tracker
│   └── utils.py             ← Drawing & I/O helpers
├── tests/
│   └── test_tracker.py      ← Pytest unit tests
├── assets/                  ← Put your test images/videos here
└── outputs/                 ← Results saved here
```

---

## Setup in IntelliJ IDEA

### 1. Open the project
`File → Open` → select the `pedestrian_detection` folder

### 2. Configure Python interpreter
`File → Settings → Project → Python Interpreter`
- Add a **virtual environment** (recommended: Python 3.9+)

### 3. Install dependencies
Open the IntelliJ terminal (`Alt+F12`) and run:
```bash
pip install -r requirements.txt
```

> **GPU (optional):** If you have a CUDA GPU, install the matching PyTorch build:
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
> ```

### 4. Run configurations
Pre-built run configs are in `.idea/runConfigurations/`. Select from the top-right dropdown:
| Config | Description |
|---|---|
| **Run — Webcam** | Live detection from default camera |
| **Run — Image** | Detect on `assets/test.jpg` |
| **Run — Video** | Detect on `assets/test.mp4` |
| **Run — Tests** | Run pytest unit tests |

---

## CLI Usage

```bash
# Webcam
python main.py

# Image
python main.py --source path/to/image.jpg

# Video file
python main.py --source path/to/video.mp4 --output outputs/result.mp4

# Larger model (more accurate)
python main.py --source video.mp4 --model yolov5m --conf 0.50

# Headless (no GUI window)
python main.py --source video.mp4 --output out.mp4 --no-display

# Disable tracking (detection only)
python main.py --no-track
```

### All options
| Flag | Default | Description |
|---|---|---|
| `--source` | `0` | Webcam index, image path, or video path |
| `--model` | `yolov5s` | `yolov5n/s/m/l/x` (n=fastest, x=best) |
| `--conf` | `0.45` | Confidence threshold |
| `--iou` | `0.45` | IOU threshold for NMS |
| `--output` | — | Save result to this path |
| `--no-display` | — | Disable preview window |
| `--no-track` | — | Disable centroid tracking |
| `--device` | auto | Force `cpu` or `cuda` |

---

## Keyboard Shortcuts (during video)
| Key | Action |
|---|---|
| `q` | Quit |

---

## How It Works

```
Frame
  │
  ▼
YOLOv5 inference (torch.hub)
  │  filters: class=person, conf≥threshold, NMS
  ▼
Centroid Tracker
  │  greedy Hungarian-style matching by pixel distance
  │  assigns persistent IDs, ages out lost tracks
  ▼
OpenCV Post-processing
  │  bounding boxes, corner accents, confidence labels
  │  motion trail per ID, count banner, FPS overlay
  ▼
Display / Save
```

---

## Running Tests

```bash
python -m pytest tests/ -v
```
# SpinePose Client Demo

MacBook M1 Pro compatible demo for **SpinePose v2** posture analysis.

## Quick Start

```bash
cd spinpose-demo
chmod +x setup.sh
./setup.sh
source venv/bin/activate
python main.py live
```

## What Works on MacBook (RGB Only)

| Metric | Status |
|--------|--------|
| Forward Head Posture | ✅ |
| Shoulder Height Asymmetry | ✅ |
| Spine Drift | ✅ |
| Pelvic Obliquity | ✅ |
| HKA Angle | ✅ |
| Knee Flexion (approx) | ✅ |
| Jaw Deviation | ✅ |
| Scapula Asymmetry | ✅ |
| 3D Reconstruction | ❌ needs depth |
| Kyphosis / Lordosis | ❌ needs depth |
| Vertebral Rotation | ❌ needs depth |
| Adams Rib Hump | ❌ needs depth |

## Hardware

| Component | MacBook M1 | Full Demo |
|-----------|------------|-----------|
| RGB Camera | ✅ Built-in | ✅ |
| Depth Sensor | ❌ | Intel RealSense D435i (~$200) |
| GPU | ✅ Apple MPS | ✅ |

## Project Structure

```
spinpose-demo/
├── main.py                  # CLI entry point
├── config.py                # Settings + MPS device detection
├── setup.sh                 # One-command Mac setup
├── capture/
│   ├── camera.py            # Webcam + RealSense
│   └── quality_gate.py      # Image quality checks
├── detection/
│   ├── spinpose_runner.py   # SpinePose v2 + MediaPipe fallback
│   └── keypoint_normalizer.py
├── analysis/
│   ├── metrics_2d.py        # RGB metrics (8 metrics)
│   └── metrics_3d.py        # Depth-dependent metrics
├── output/
│   ├── report_generator.py  # HTML reports
│   └── visualizer.py        # Keypoint overlay
├── api/
│   └── server.py            # FastAPI REST API
└── demo_data/
    └── images/              # Add test photos here
```

## Commands

```bash
# Live camera demo (SPACE = capture, Q = quit)
python main.py live

# Process all test images in demo_data/images/
python main.py batch

# Single image
python main.py image demo_data/images/front_test.jpg --view front

# REST API on http://127.0.0.1:8000
python main.py api

# Streamlit UI (browser)
streamlit run streamlit_app.py
```

## API Endpoints

- `GET /health` — backend + device info
- `POST /analyze/upload` — upload image, get metrics JSON
- `POST /report/upload` — upload image, get HTML report

## SpinePose License

SpinePose is **CC-BY-NC-4.0** (non-commercial only).  
Client must confirm academic/non-commercial access before production use.

Source: https://github.com/dfki-av/spinepose

## Phase 1 Recommendation

1. **Demo now:** MacBook camera + test photos → validate 2D metrics with client
2. **Phase 2:** Buy Intel RealSense D435i when client approves → enable full 3D metrics

## Optional: RealSense Setup

```bash
pip install pyrealsense2
python main.py live  # with depth when connected
```

---

*SpinePose & YOLO — Phase 1 Demo*

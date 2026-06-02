# SpinePose Client Demo

MacBook M1 Pro compatible demo for **SpinePose v2** posture analysis.

## Quick Start

### Option A — One-command setup (macOS)

```bash
cd spinpose-demo
chmod +x setup.sh
./setup.sh
source venv/bin/activate
streamlit run streamlit_app.py
```

### Option B — Manual setup (any OS)

```bash
# 1. Clone the repo
git clone https://github.com/naeemahmedpnl/spinpose.git
cd spinpose

# 2. Create & activate a virtual environment
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 4. Run the Streamlit web app (opens in browser)
streamlit run streamlit_app.py
```

The app opens automatically at **http://localhost:8501**.

## Run the App

```bash
# Streamlit web UI (recommended — browser, upload/snap/live)
streamlit run streamlit_app.py

# Streamlit on a custom port
streamlit run streamlit_app.py --server.port 8502

# Live camera demo via CLI (SPACE = capture, Q = quit)
python main.py live

# REST API on http://127.0.0.1:8000
python main.py api
```

> First run downloads the SpinePose v2 models (~once), so it may take a few minutes.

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

## All CLI Commands

```bash
# Live camera demo (SPACE = capture, Q = quit)
python main.py live

# Process all test images in demo_data/images/
python main.py batch

# Single image
python main.py image demo_data/images/front_test.jpg --view front

# REST API on http://127.0.0.1:8000
python main.py api

# Streamlit web UI (browser)
streamlit run streamlit_app.py
```

## Deploy on Streamlit Cloud

1. Push the repo to GitHub (already done).
2. Go to **https://share.streamlit.io** and sign in with GitHub.
3. **Create app** → Repository: `naeemahmedpnl/spinpose`, Branch: `main`, Main file: `streamlit_app.py`.
4. **Deploy**. (Live webcam works only locally; on the cloud use *Snap Photo* / *Upload*.)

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

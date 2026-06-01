"""FastAPI REST server for SpinePose demo."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from analysis.metrics_2d import Metrics2D
from analysis.metrics_3d import Metrics3D
from capture.camera import load_image
from capture.quality_gate import QualityGate
from config import DEVICE, OUTPUT_DIR
from detection.spinpose_runner import SpinePoseRunner
from output.report_generator import ReportGenerator
from output.visualizer import draw_pose

app = FastAPI(title="SpinePose Demo API", version="1.0.0")

_runner: Optional[SpinePoseRunner] = None
_metrics_2d = Metrics2D()
_metrics_3d = Metrics3D()
_quality = QualityGate()
_reporter = ReportGenerator()


def get_runner() -> SpinePoseRunner:
    global _runner
    if _runner is None:
        _runner = SpinePoseRunner()
    return _runner


@app.get("/")
def root():
    return {
        "service": "SpinePose Client Demo",
        "device": DEVICE,
        "endpoints": ["/health", "/analyze", "/analyze/upload", "/report/upload"],
    }


@app.get("/health")
def health():
    runner = get_runner()
    return {"status": "ok", "backend": runner.backend, "device": DEVICE}


@app.post("/analyze/upload")
async def analyze_upload(view: str = "front", file: UploadFile = File(...)):
    data = await file.read()
    arr = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        return JSONResponse({"error": "Invalid image"}, status_code=400)

    quality = _quality.evaluate(image)
    runner = get_runner()
    detection = runner.predict(image)
    metrics_2d = _metrics_2d.compute_all(detection, view=view)
    metrics_3d = _metrics_3d.compute_all(detection, depth=None)

    vis = draw_pose(image, detection)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    vis_path = OUTPUT_DIR / "latest_overlay.jpg"
    cv2.imwrite(str(vis_path), vis)

    return {
        "quality": quality.summary(),
        "quality_messages": quality.messages,
        "backend": detection.backend,
        "keypoints_detected": detection.num_keypoints,
        "metrics_2d": [m.to_dict() for m in metrics_2d],
        "metrics_3d": [m.to_dict() for m in metrics_3d],
        "overlay": str(vis_path),
    }


@app.post("/report/upload")
async def report_upload(view: str = "front", file: UploadFile = File(...)):
    data = await file.read()
    arr = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        return JSONResponse({"error": "Invalid image"}, status_code=400)

    quality = _quality.evaluate(image)
    runner = get_runner()
    detection = runner.predict(image)
    metrics_2d = _metrics_2d.compute_all(detection, view=view)
    metrics_3d = _metrics_3d.compute_all(detection, depth=None)
    vis = draw_pose(image, detection)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    vis_path = OUTPUT_DIR / "report_overlay.jpg"
    cv2.imwrite(str(vis_path), vis)

    report_path = _reporter.generate_html(
        metrics_2d=metrics_2d,
        metrics_3d=metrics_3d,
        quality=quality,
        backend=detection.backend,
        view=view,
        image_path=str(vis_path.name),
    )
    return FileResponse(report_path, media_type="text/html", filename=report_path.name)

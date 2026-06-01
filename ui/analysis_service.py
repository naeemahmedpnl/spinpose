"""Bridge Streamlit UI to SpinePose demo backend."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from analysis.metrics_2d import MetricResult, Metrics2D
from analysis.metrics_3d import Metrics3D
from capture.quality_gate import QualityGate
from config import DEVICE, OUTPUT_DIR
from detection.spinpose_runner import DetectionResult, SpinePoseRunner
from output.visualizer import draw_pose

VIEW_MAP = {
    "Front": "front",
    "Side": "side",
    "Back": "back",
    "Adams": "adams",
}


def get_runner() -> SpinePoseRunner:
    return SpinePoseRunner()


def bgr_from_upload(file_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(file_bytes, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode image.")
    return image


def bgr_from_camera_input(cam) -> np.ndarray:
    """Handle st.camera_input (UploadedFile) and legacy PIL returns."""
    if cam is None:
        raise ValueError("No camera input.")
    if hasattr(cam, "getvalue"):
        return bgr_from_upload(cam.getvalue())
    if hasattr(cam, "convert"):
        from PIL import Image

        if isinstance(cam, Image.Image):
            rgb = np.array(cam.convert("RGB"))
        else:
            rgb = np.array(cam.convert("RGB"))
        return bgr_from_pil_rgb(rgb)
    raise TypeError(f"Unsupported camera input: {type(cam)}")


def bgr_from_pil_rgb(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def estimate_mm_scale(detection: DetectionResult, height_cm: float) -> float:
    """Convert normalized torso scale to mm per pixel."""
    if detection.num_keypoints == 0 or height_cm <= 0:
        return 1.0
    lookup = {n: i for i, n in enumerate(detection.skeleton_names)}
    ls = lookup.get("left_shoulder")
    rs = lookup.get("right_shoulder")
    lh = lookup.get("left_hip")
    rh = lookup.get("right_hip")
    if None in (ls, rs, lh, rh):
        return 1.0
    kp = detection.keypoints
    shoulder_mid = (kp[ls] + kp[rs]) / 2
    hip_mid = (kp[lh] + kp[rh]) / 2
    torso_px = float(np.linalg.norm(shoulder_mid - hip_mid))
    if torso_px < 1:
        return 1.0
    # Approx torso ~30% of stature
    torso_mm = height_cm * 10 * 0.30
    return torso_mm / torso_px


def _ui_status(metric: MetricResult) -> str:
    if not metric.available:
        return "unavail"
    if metric.status == "normal":
        return "normal"
    if metric.status == "mild":
        return "warning"
    return "alert"


def _format_value(metric: MetricResult, mm_scale: float) -> Tuple[Any, str]:
    if not metric.available:
        return "N/A — 2D only", ""
    if metric.unit == "px" and mm_scale > 0:
        return round(metric.value * mm_scale, 1), "mm"
    return round(metric.value, 1), metric.unit


def metrics_for_ui(
    metrics_2d: List[MetricResult],
    metrics_3d: List[MetricResult],
    view: str,
    mm_scale: float = 1.0,
) -> Dict[str, dict]:
    rows: Dict[str, dict] = {}
    for m in metrics_2d + metrics_3d:
        val, unit = _format_value(m, mm_scale)
        rows[m.name] = {
            "value": val,
            "unit": unit,
            "status": _ui_status(m),
            "normal_range": m.description[:40],
            "view": view,
            "available": m.available,
            "raw_status": m.status,
        }
    return rows


def run_analysis(
    image_bgr: np.ndarray,
    view: str = "front",
    profile: Optional[dict] = None,
    runner: Optional[SpinePoseRunner] = None,
) -> dict:
    profile = profile or {}
    runner = runner or get_runner()
    quality = QualityGate().evaluate(image_bgr)
    detection = runner.predict(image_bgr)
    metrics_2d = Metrics2D().compute_all(detection, view=view.lower())
    metrics_3d = Metrics3D().compute_all(detection, depth=None)
    overlay = draw_pose(image_bgr, detection)
    mm_scale = estimate_mm_scale(detection, float(profile.get("height", 170)))
    ui_metrics = metrics_for_ui(metrics_2d, metrics_3d, view, mm_scale)
    conf = float(np.mean(detection.scores)) if detection.num_keypoints else 0.0
    return {
        "overlay_bgr": overlay,
        "detection": detection,
        "quality": quality,
        "metrics_2d": metrics_2d,
        "metrics_3d": metrics_3d,
        "ui_metrics": ui_metrics,
        "confidence_avg": round(conf, 3),
        "keypoint_count": detection.num_keypoints,
        "backend": detection.backend,
        "device": DEVICE,
        "mm_scale": mm_scale,
    }


def posture_score(ui_metrics: Dict[str, dict]) -> int:
    available = [m for m in ui_metrics.values() if m.get("available")]
    if not available:
        return 0
    normal = sum(1 for m in available if m["status"] == "normal")
    return int((normal / len(available)) * 100)


def _video_writer(output_path: Path, fps: float, width: int, height: int) -> cv2.VideoWriter:
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*codec),
            fps,
            (width, height),
        )
        if writer.isOpened():
            return writer
        writer.release()
    raise RuntimeError("Could not create output video writer.")


def process_video_frames(
    video_path: str,
    view: str = "front",
    profile: Optional[dict] = None,
    max_frames: int = 0,
    sample_every: int = 5,
    runner: Optional[SpinePoseRunner] = None,
    progress_callback: Optional[Callable[[int, int, int, int], None]] = None,
    output_path: Optional[str] = None,
) -> dict:
    """Annotate the full uploaded video with skeleton overlays.

    Runs SpinePose every ``sample_every`` frames and reuses the latest pose on
    intermediate frames so the overlay follows movement through the clip.
    """
    profile = profile or {}
    runner = runner or get_runner()
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if max_frames <= 0 and total_frames > 0:
        max_frames = total_frames
    elif max_frames <= 0:
        max_frames = 10_000

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if output_path:
        out_path = Path(output_path)
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = OUTPUT_DIR / f"video_overlay_{stamp}.mp4"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    writer = _video_writer(out_path, fps, width, height)
    metrics_2d = Metrics2D()
    metrics_3d = Metrics3D()
    view_key = view.lower()

    last_detection: Optional[DetectionResult] = None
    best_result: dict = {}
    best_confidence = -1.0
    preview_overlay: Optional[np.ndarray] = None
    last_overlay: Optional[np.ndarray] = None
    frame_idx = 0
    written = 0
    inference_count = 0
    mm_scale = 1.0

    while written < max_frames:
        ok, frame = cap.read()
        if not ok:
            break

        run_inference = frame_idx % sample_every == 0 or last_detection is None
        if run_inference:
            detection = runner.predict(frame)
            inference_count += 1
            if detection.num_keypoints > 0:
                last_detection = detection
                conf = float(np.mean(detection.scores))
                if conf > best_confidence:
                    best_confidence = conf
                    m2d = metrics_2d.compute_all(detection, view=view_key)
                    m3d = metrics_3d.compute_all(detection, depth=None)
                    mm_scale = estimate_mm_scale(detection, float(profile.get("height", 170)))
                    best_result = {
                        "ui_metrics": metrics_for_ui(m2d, m3d, view, mm_scale),
                        "confidence_avg": round(conf, 3),
                        "keypoint_count": detection.num_keypoints,
                        "quality": QualityGate().evaluate(frame),
                    }

        if last_detection is not None and last_detection.num_keypoints > 0:
            vis = draw_pose(frame, last_detection)
        else:
            vis = frame.copy()

        writer.write(vis)
        if preview_overlay is None and last_detection is not None:
            preview_overlay = vis.copy()
        last_overlay = vis
        written += 1
        frame_idx += 1

        if progress_callback:
            progress_callback(written, max_frames, frame_idx, total_frames or max_frames)

    cap.release()
    writer.release()

    if written == 0:
        out_path.unlink(missing_ok=True)
        return {
            "frame_count": 0,
            "inference_count": 0,
            "output_video_path": None,
            "preview_overlay": None,
            "last_overlay": None,
            "ui_metrics": {},
            "confidence_avg": 0,
            "keypoint_count": 0,
            "quality": None,
            "error": "No frames could be read from video.",
        }

    if not best_result:
        out_path.unlink(missing_ok=True)
        return {
            "frame_count": written,
            "inference_count": inference_count,
            "output_video_path": None,
            "preview_overlay": preview_overlay,
            "last_overlay": last_overlay,
            "ui_metrics": {},
            "confidence_avg": 0,
            "keypoint_count": 0,
            "quality": None,
            "error": "No person detected in video. Use clear full-body footage.",
        }

    return {
        "frame_count": written,
        "inference_count": inference_count,
        "output_video_path": str(out_path),
        "preview_overlay": preview_overlay,
        "last_overlay": last_overlay,
        "ui_metrics": best_result.get("ui_metrics", {}),
        "confidence_avg": best_result.get("confidence_avg", 0),
        "keypoint_count": best_result.get("keypoint_count", 0),
        "quality": best_result.get("quality"),
        "error": None,
    }


def build_report_text(profile: dict, ui_metrics: dict, score: int) -> str:
    lines = [
        "SPINEPOSE POSTURE REPORT",
        "========================",
        f"Name: {profile.get('name', '—')}",
        f"Age: {profile.get('age', '—')}",
        f"Patient: {profile.get('gender', '—')} | {profile.get('height', '—')} cm | {profile.get('weight', '—')} kg",
        f"Activity: {profile.get('activity', '—')}",
        f"Analysis: SpinePose v2 · Device {DEVICE}",
        f"Posture Score: {score}/100",
        "",
        "METRICS",
        "-------",
    ]
    for name, data in ui_metrics.items():
        lines.append(f"{name}: {data['value']}{data['unit']} [{data['status'].upper()}]")
    return "\n".join(lines)

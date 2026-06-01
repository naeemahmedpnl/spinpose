"""Smooth live webcam preview with periodic same-thread SpinePose inference."""

from __future__ import annotations

import time
from typing import Any, Dict, Optional

import cv2
import numpy as np

from output.visualizer import draw_pose

# Module-level cache — ONNX/SpinePose must stay on main thread (no threading)
_live_cache: Dict[str, Any] = {
    "result": None,
    "last_infer_ts": 0.0,
}


def read_latest_frame(cap) -> tuple[bool, Optional[np.ndarray]]:
    """Drop buffered frames for lower latency."""
    if cap is None or not cap.isOpened():
        return False, None
    for _ in range(2):
        cap.grab()
    ok, frame = cap.retrieve()
    if not ok:
        ok, frame = cap.read()
    return ok, frame


def get_cached_overlay(frame: np.ndarray) -> tuple[np.ndarray, Optional[dict]]:
    cached = _live_cache.get("result")
    if cached is None:
        return frame, None
    detection = cached.get("detection")
    if detection is None or detection.num_keypoints == 0:
        return frame, cached
    return draw_pose(frame, detection), cached


def tick_live_frame(
    cap,
    view: str,
    profile: dict,
    runner,
    run_analysis_fn,
    infer_interval: float = 2.0,
    frame_counter: int = 0,
) -> tuple[Optional[np.ndarray], Optional[dict], int]:
    """
    Preview tick on main thread only — avoids segfaults from threaded ONNX/OpenCV.
    Inference runs here every `infer_interval` seconds (brief pause, no crash).
    """
    ok, frame = read_latest_frame(cap)
    if not ok or frame is None:
        return None, None, frame_counter

    frame_counter += 1
    now = time.time()
    if (now - _live_cache.get("last_infer_ts", 0.0)) >= infer_interval:
        try:
            result = run_analysis_fn(frame.copy(), view=view, profile=profile, runner=runner)
            _live_cache["result"] = result
            _live_cache["last_infer_ts"] = now
        except Exception:
            pass

    display, cached = get_cached_overlay(frame)
    return display, cached, frame_counter


def start_live(cap_index: int = 0):
    from ui.camera_utils import open_webcam

    cap = open_webcam(cap_index)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    _live_cache["result"] = None
    _live_cache["last_infer_ts"] = 0.0
    return cap


def stop_live(cap) -> None:
    from ui.camera_utils import release_webcam

    release_webcam(cap)
    _live_cache["result"] = None
    _live_cache["last_infer_ts"] = 0.0

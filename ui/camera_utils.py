"""OpenCV live webcam helpers for Streamlit."""

from __future__ import annotations

import cv2


def open_webcam(index: int = 0) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(
            "Could not open webcam. Allow camera access in System Settings → Privacy."
        )
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def release_webcam(cap: cv2.VideoCapture | None) -> None:
    if cap is not None and cap.isOpened():
        cap.release()

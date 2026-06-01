"""Draw keypoints and skeleton on image."""

from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np

from detection.spinpose_runner import DetectionResult

SKELETON_EDGES = [
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("left_hip", "right_hip"),
    ("left_hip", "hip"),
    ("right_hip", "hip"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
    ("head", "neck_03"),
    ("neck_03", "neck_02"),
    ("neck_02", "neck"),
    ("neck", "spine_05"),
    ("spine_05", "spine_04"),
    ("spine_04", "spine_03"),
    ("spine_03", "spine_02"),
    ("spine_02", "spine_01"),
    ("spine_01", "hip"),
]

SPINE_KEYPOINTS = {"neck", "neck_02", "neck_03", "spine_01", "spine_02", "spine_03", "spine_04", "spine_05", "hip"}


def draw_pose(
    image: np.ndarray,
    result: DetectionResult,
    min_score: float = 0.3,
) -> np.ndarray:
    canvas = image.copy()
    lookup = {name: i for i, name in enumerate(result.skeleton_names)}
    h, w = canvas.shape[:2]

    def pt(name: str) -> Tuple[int, int] | None:
        idx = lookup.get(name)
        if idx is None or result.scores[idx] < min_score:
            return None
        x, y = result.keypoints[idx][:2]
        return int(x), int(y)

    for a, b in SKELETON_EDGES:
        pa, pb = pt(a), pt(b)
        if pa and pb:
            color = (0, 255, 128) if a in SPINE_KEYPOINTS or b in SPINE_KEYPOINTS else (80, 180, 255)
            cv2.line(canvas, pa, pb, color, 2, cv2.LINE_AA)

    for i, (kp, score) in enumerate(zip(result.keypoints, result.scores)):
        if score < min_score:
            continue
        x, y = int(kp[0]), int(kp[1])
        name = result.skeleton_names[i]
        color = (255, 80, 80) if name in SPINE_KEYPOINTS else (80, 180, 255)
        cv2.circle(canvas, (x, y), 4, color, -1, cv2.LINE_AA)

    label = f"Backend: {result.backend} | Keypoints: {result.num_keypoints}"
    cv2.rectangle(canvas, (0, 0), (w, 28), (0, 0, 0), -1)
    cv2.putText(canvas, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas

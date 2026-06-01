"""SpinePose v2 inference wrapper with M1 support."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional

import cv2
import numpy as np

from config import SPINEPOSE_MODE, SPINEPOSE_MODEL_VERSION


@dataclass
class DetectionResult:
    keypoints: np.ndarray  # shape (N, 2)
    scores: np.ndarray  # shape (N,)
    backend: str
    skeleton_names: List[str] = field(default_factory=list)
    raw: Optional[Any] = None

    @property
    def num_keypoints(self) -> int:
        return int(self.keypoints.shape[0])


# SpineTrack 37 keypoints from spinepose metainfo
SPINETRACK_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
    "head", "neck", "hip",
    "left_big_toe", "right_big_toe", "left_small_toe", "right_small_toe",
    "left_heel", "right_heel",
    "spine_01", "spine_02", "spine_03", "spine_04", "spine_05",
    "left_latissimus", "right_latissimus", "left_clavicle", "right_clavicle",
    "neck_02", "neck_03",
]


class SpinePoseRunner:
    """Runs SpinePose v2 (ONNX) — downloads models on first use."""

    _shared_estimator = None

    def __init__(self, mode: str = SPINEPOSE_MODE) -> None:
        self.mode = mode
        self.backend = "spinepose"
        self._estimator = self._get_estimator()

    @classmethod
    def _get_estimator(cls):
        if cls._shared_estimator is None:
            from spinepose import SpinePoseEstimator

            cls._shared_estimator = SpinePoseEstimator(
                mode=SPINEPOSE_MODE,
                device="auto",
                model_version=SPINEPOSE_MODEL_VERSION,
                detector="rfdetr",
            )
        return cls._shared_estimator

    def predict(self, image: np.ndarray) -> DetectionResult:
        keypoints, scores = self._estimator(image)
        kp = np.asarray(keypoints, dtype=np.float32)
        sc = np.asarray(scores, dtype=np.float32).reshape(-1)

        if kp.size == 0:
            return DetectionResult(
                keypoints=np.zeros((0, 2), dtype=np.float32),
                scores=np.zeros((0,), dtype=np.float32),
                backend=self.backend,
                skeleton_names=[],
            )

        if kp.ndim == 3:
            kp = kp[0]
        if sc.ndim == 2:
            sc = sc[0]

        names = SPINETRACK_NAMES[: kp.shape[0]]
        return DetectionResult(
            keypoints=kp[:, :2],
            scores=sc,
            backend=self.backend,
            skeleton_names=names,
        )

    def visualize(self, image: np.ndarray, result: DetectionResult) -> np.ndarray:
        try:
            return self._estimator.visualize(image, result.keypoints, result.scores)
        except Exception:
            from output.visualizer import draw_pose

            return draw_pose(image, result)

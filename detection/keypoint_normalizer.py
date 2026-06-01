"""Normalize keypoints to body-centric coordinates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from detection.spinpose_runner import DetectionResult


@dataclass
class NormalizedPose:
    keypoints: np.ndarray  # normalized (N, 2) relative to hip center, scaled by torso
    names: List[str]
    scale: float
    center: np.ndarray
    lookup: Dict[str, int]

    def get(self, name: str, default: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        idx = self.lookup.get(name)
        if idx is None:
            return default
        return self.keypoints[idx]


class KeypointNormalizer:
    """Maps pixel keypoints to normalized space for metric computation."""

    SHOULDER_LEFT = "left_shoulder"
    SHOULDER_RIGHT = "right_shoulder"
    HIP_LEFT = "left_hip"
    HIP_RIGHT = "right_hip"

    def normalize(self, result: DetectionResult) -> NormalizedPose:
        lookup = {name: i for i, name in enumerate(result.skeleton_names)}
        kp = result.keypoints[:, :2].astype(np.float32)

        left_hip = self._require(kp, lookup, self.HIP_LEFT)
        right_hip = self._require(kp, lookup, self.HIP_RIGHT)
        left_shoulder = self._require(kp, lookup, self.SHOULDER_LEFT)
        right_shoulder = self._require(kp, lookup, self.SHOULDER_RIGHT)

        center = (left_hip + right_hip) / 2
        shoulder_mid = (left_shoulder + right_shoulder) / 2
        scale = max(float(np.linalg.norm(shoulder_mid - center)), 1.0)

        normalized = (kp - center) / scale
        return NormalizedPose(
            keypoints=normalized,
            names=list(result.skeleton_names),
            scale=scale,
            center=center,
            lookup=lookup,
        )

    @staticmethod
    def _require(
        kp: np.ndarray, lookup: Dict[str, int], name: str
    ) -> np.ndarray:
        if name not in lookup:
            raise ValueError(f"Missing required keypoint: {name}")
        return kp[lookup[name]]

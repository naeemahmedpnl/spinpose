"""RGB-only posture metrics (MacBook camera demo)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from detection.keypoint_normalizer import KeypointNormalizer, NormalizedPose
from detection.spinpose_runner import DetectionResult


@dataclass
class MetricResult:
    name: str
    value: float
    unit: str
    status: str  # normal | mild | moderate | unavailable
    description: str
    available: bool = True

    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "value": round(self.value, 2),
            "unit": self.unit,
            "status": self.status,
            "description": self.description,
            "available": self.available,
        }


class Metrics2D:
    """Compute 2D metrics from RGB keypoints only."""

    def __init__(self) -> None:
        self.normalizer = KeypointNormalizer()

    def compute_all(
        self, detection: DetectionResult, view: str = "front"
    ) -> List[MetricResult]:
        if detection.num_keypoints == 0:
            return [self._unavailable("All metrics", "No person detected.")]

        pose = self.normalizer.normalize(detection)
        metrics = [
            self.forward_head_posture(pose, detection),
            self.shoulder_height_asymmetry(pose),
            self.spine_drift(pose),
            self.pelvic_obliquity(pose),
            self.hka_angle(pose, side="left"),
            self.hka_angle(pose, side="right"),
            self.knee_flexion(pose, side="left"),
            self.knee_flexion(pose, side="right"),
            self.jaw_deviation(pose, detection),
            self.scapula_asymmetry(pose, detection),
        ]
        return metrics

    def forward_head_posture(
        self, pose: NormalizedPose, detection: DetectionResult
    ) -> MetricResult:
        ear = pose.get("left_ear")
        if ear is None:
            ear = pose.get("right_ear")
        ls, rs = pose.get("left_shoulder"), pose.get("right_shoulder")
        if ear is None or ls is None or rs is None:
            return self._unavailable("Forward Head Posture", "Ear/shoulder not visible.")

        shoulder_mid = (ls + rs) / 2
        # Horizontal offset of ear ahead of shoulder (side/front proxy)
        offset = float(ear[0] - shoulder_mid[0]) * pose.scale
        angle = math.degrees(math.atan2(abs(offset), pose.scale * 0.5))
        return MetricResult(
            name="Forward Head Posture",
            value=angle,
            unit="deg",
            status=self._classify(angle, mild=10, moderate=20),
            description="Neck forward angle relative to shoulder line.",
        )

    def shoulder_height_asymmetry(self, pose: NormalizedPose) -> MetricResult:
        ls, rs = pose.get("left_shoulder"), pose.get("right_shoulder")
        if ls is None or rs is None:
            return self._unavailable("Shoulder Height Asymmetry", "Shoulders not detected.")
        diff_px = abs(float(ls[1] - rs[1])) * pose.scale
        return MetricResult(
            name="Shoulder Height Asymmetry",
            value=diff_px,
            unit="px",
            status=self._classify(diff_px, mild=8, moderate=15),
            description="Vertical height difference between shoulders.",
        )

    def spine_drift(self, pose: NormalizedPose) -> MetricResult:
        spine_names = ["spine_01", "spine_02", "spine_03", "spine_04", "spine_05"]
        xs = [pose.get(n)[0] for n in spine_names if pose.get(n) is not None]
        if len(xs) < 3:
            return self._unavailable("Spine Drift", "Spine keypoints not available.")
        drift = float(np.std(xs)) * pose.scale
        return MetricResult(
            name="Spine Drift",
            value=drift,
            unit="px",
            status=self._classify(drift, mild=5, moderate=12),
            description="Lateral deviation of spine from midline.",
        )

    def pelvic_obliquity(self, pose: NormalizedPose) -> MetricResult:
        lh, rh = pose.get("left_hip"), pose.get("right_hip")
        if lh is None or rh is None:
            return self._unavailable("Pelvic Obliquity", "Hips not detected.")
        angle = math.degrees(math.atan2(float(rh[1] - lh[1]), float(rh[0] - lh[0])))
        return MetricResult(
            name="Pelvic Obliquity",
            value=abs(angle),
            unit="deg",
            status=self._classify(abs(angle), mild=3, moderate=7),
            description="Tilt angle of pelvis in frontal plane.",
        )

    def hka_angle(self, pose: NormalizedPose, side: str = "left") -> MetricResult:
        hip = pose.get(f"{side}_hip")
        knee = pose.get(f"{side}_knee")
        ankle = pose.get(f"{side}_ankle")
        if hip is None or knee is None or ankle is None:
            return self._unavailable(
                f"HKA Angle ({side})", f"{side} leg keypoints missing."
            )
        angle = self._angle_at_joint(hip, knee, ankle)
        deviation = abs(angle - 180.0)
        return MetricResult(
            name=f"HKA Angle ({side})",
            value=deviation,
            unit="deg",
            status=self._classify(deviation, mild=5, moderate=10),
            description="Hip-knee-ankle alignment deviation from straight.",
        )

    def knee_flexion(self, pose: NormalizedPose, side: str = "left") -> MetricResult:
        hip = pose.get(f"{side}_hip")
        knee = pose.get(f"{side}_knee")
        ankle = pose.get(f"{side}_ankle")
        if hip is None or knee is None or ankle is None:
            return self._unavailable(
                f"Knee Flexion ({side})", f"{side} leg keypoints missing."
            )
        angle = self._angle_at_joint(hip, knee, ankle)
        flexion = max(0.0, 180.0 - angle)
        return MetricResult(
            name=f"Knee Flexion ({side})",
            value=flexion,
            unit="deg",
            status=self._classify(flexion, mild=10, moderate=20),
            description="Approximate knee bend from 2D projection.",
        )

    def jaw_deviation(
        self, pose: NormalizedPose, detection: DetectionResult
    ) -> MetricResult:
        nose = pose.get("nose")
        spine = pose.get("neck")
        if spine is None:
            spine = pose.get("spine_05")
        if nose is None or spine is None:
            return self._unavailable("Jaw Deviation", "Head/spine keypoints missing.")
        offset = abs(float(nose[0] - spine[0])) * pose.scale
        return MetricResult(
            name="Jaw Deviation",
            value=offset,
            unit="px",
            status=self._classify(offset, mild=6, moderate=12),
            description="Horizontal offset of nose from upper spine.",
        )

    def scapula_asymmetry(
        self, pose: NormalizedPose, detection: DetectionResult
    ) -> MetricResult:
        ls, rs = pose.get("left_shoulder"), pose.get("right_shoulder")
        spine = pose.get("spine_03")
        if spine is None:
            spine = pose.get("neck")
        if ls is None or rs is None or spine is None:
            return self._unavailable("Scapula Asymmetry", "Shoulder/spine not visible.")
        left_dist = abs(float(ls[0] - spine[0]))
        right_dist = abs(float(rs[0] - spine[0]))
        asymmetry = abs(left_dist - right_dist) * pose.scale
        return MetricResult(
            name="Scapula Asymmetry",
            value=asymmetry,
            unit="px",
            status=self._classify(asymmetry, mild=5, moderate=10),
            description="Shoulder-to-spine distance asymmetry proxy.",
        )

    @staticmethod
    def _angle_at_joint(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
        ba = a - b
        bc = c - b
        cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
        cos_angle = float(np.clip(cos_angle, -1.0, 1.0))
        return math.degrees(math.acos(cos_angle))

    @staticmethod
    def _classify(value: float, mild: float, moderate: float) -> str:
        if value < mild:
            return "normal"
        if value < moderate:
            return "mild"
        return "moderate"

    @staticmethod
    def _unavailable(name: str, reason: str) -> MetricResult:
        return MetricResult(
            name=name,
            value=0.0,
            unit="",
            status="unavailable",
            description=reason,
            available=False,
        )

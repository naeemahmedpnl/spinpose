"""Image quality checks before inference."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import cv2
import numpy as np

from config import MAX_BRIGHTNESS, MIN_BRIGHTNESS, MIN_PERSON_AREA_RATIO, MIN_SHARPNESS


@dataclass
class QualityReport:
    passed: bool
    brightness: float
    sharpness: float
    person_area_ratio: float
    messages: List[str] = field(default_factory=list)

    def summary(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        return (
            f"[{status}] brightness={self.brightness:.0f}, "
            f"sharpness={self.sharpness:.1f}, "
            f"person_area={self.person_area_ratio:.0%}"
        )


class QualityGate:
    """Validates capture quality for reliable pose estimation."""

    def evaluate(self, image: np.ndarray) -> QualityReport:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        brightness = float(np.mean(gray))
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        person_area_ratio = self._estimate_person_area(image)

        messages: List[str] = []
        passed = True

        if brightness < MIN_BRIGHTNESS:
            passed = False
            messages.append("Too dark — increase lighting.")
        elif brightness > MAX_BRIGHTNESS:
            passed = False
            messages.append("Overexposed — reduce lighting or exposure.")

        if sharpness < MIN_SHARPNESS:
            passed = False
            messages.append("Image too blurry — hold still or adjust focus.")

        if person_area_ratio < MIN_PERSON_AREA_RATIO:
            passed = False
            messages.append(
                f"Person too small in frame — stand ~{2.5:.1f}m from camera."
            )

        if passed:
            messages.append("Quality OK for pose estimation.")

        return QualityReport(
            passed=passed,
            brightness=brightness,
            sharpness=sharpness,
            person_area_ratio=person_area_ratio,
            messages=messages,
        )

    @staticmethod
    def _estimate_person_area(image: np.ndarray) -> float:
        """Rough foreground ratio using edge density in center column."""
        h, w = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        center = edges[:, int(w * 0.25) : int(w * 0.75)]
        edge_ratio = float(np.count_nonzero(center)) / center.size
        return min(1.0, edge_ratio * 4.0)

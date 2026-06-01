"""Depth-dependent metrics — require Intel RealSense or depth maps."""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from analysis.metrics_2d import MetricResult
from detection.spinpose_runner import DetectionResult


class Metrics3D:
    """3D metrics blocked without depth sensor (MacBook camera limitation)."""

    DEPTH_REQUIRED = [
        "3D Reconstruction",
        "Kyphosis",
        "Lordosis",
        "Vertebral Rotation",
        "Adams Rib Hump",
    ]

    def compute_all(
        self,
        detection: DetectionResult,
        depth: Optional[np.ndarray] = None,
    ) -> List[MetricResult]:
        if depth is None:
            return [
                MetricResult(
                    name=name,
                    value=0.0,
                    unit="",
                    status="unavailable",
                    description=(
                        "Requires 16-bit depth sensor (Intel RealSense D435i). "
                        "MacBook built-in camera provides RGB only."
                    ),
                    available=False,
                )
                for name in self.DEPTH_REQUIRED
            ]

        return [
            self._placeholder_3d(name, detection, depth) for name in self.DEPTH_REQUIRED
        ]

    def _placeholder_3d(
        self, name: str, detection: DetectionResult, depth: np.ndarray
    ) -> MetricResult:
        """Stub values when depth is present — extend with real 3D geometry."""
        depth_mm = float(np.median(depth[depth > 0])) if np.any(depth > 0) else 0.0
        return MetricResult(
            name=name,
            value=depth_mm / 10.0,
            unit="mm (proxy)",
            status="normal",
            description=f"{name} computed from depth map (demo placeholder).",
            available=True,
        )

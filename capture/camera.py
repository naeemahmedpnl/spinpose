"""MacBook webcam and optional Intel RealSense capture."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Generator, Optional, Tuple

import cv2
import numpy as np

from config import CAMERA_HEIGHT, CAMERA_INDEX, CAMERA_WIDTH


@dataclass
class FrameBundle:
    rgb: np.ndarray
    depth: Optional[np.ndarray] = None
    timestamp: float = 0.0
    source: str = "webcam"


class CameraCapture:
    """Built-in MacBook / USB RGB camera via OpenCV."""

    def __init__(
        self,
        index: int = CAMERA_INDEX,
        width: int = CAMERA_WIDTH,
        height: int = CAMERA_HEIGHT,
    ) -> None:
        self.index = index
        self.width = width
        self.height = height
        self._cap: Optional[cv2.VideoCapture] = None

    def open(self) -> None:
        self._cap = cv2.VideoCapture(self.index)
        if not self._cap.isOpened():
            raise RuntimeError(
                f"Could not open camera index {self.index}. "
                "Check System Settings → Privacy → Camera."
            )
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

    def read(self) -> FrameBundle:
        if self._cap is None:
            self.open()
        assert self._cap is not None
        ok, frame = self._cap.read()
        if not ok:
            raise RuntimeError("Failed to read frame from camera.")
        return FrameBundle(rgb=frame, timestamp=time.time(), source="webcam")

    def stream(self) -> Generator[FrameBundle, None, None]:
        self.open()
        while True:
            yield self.read()

    def capture_photo(self, output_path: Path) -> FrameBundle:
        bundle = self.read()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), bundle.rgb)
        return bundle

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "CameraCapture":
        self.open()
        return self

    def __exit__(self, *_args) -> None:
        self.release()


class DepthCapture:
    """Intel RealSense D435i — optional for full 3D demo."""

    def __init__(self, width: int = 640, height: int = 480, fps: int = 30) -> None:
        self.width = width
        self.height = height
        self.fps = fps
        self._pipeline = None
        self._available = False

    @staticmethod
    def is_available() -> bool:
        try:
            import pyrealsense2 as rs  # noqa: F401

            return True
        except ImportError:
            return False

    def open(self) -> None:
        try:
            import pyrealsense2 as rs
        except ImportError as exc:
            raise RuntimeError(
                "pyrealsense2 not installed. Run: pip install pyrealsense2"
            ) from exc

        self._pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)
        config.enable_stream(
            rs.stream.depth, self.width, self.height, rs.format.z16, self.fps
        )
        self._pipeline.start(config)
        self._available = True

    def read(self) -> FrameBundle:
        if not self._available:
            self.open()
        assert self._pipeline is not None
        frames = self._pipeline.wait_for_frames()
        color = np.asanyarray(frames.get_color_frame().get_data())
        depth = np.asanyarray(frames.get_depth_frame().get_data())
        return FrameBundle(rgb=color, depth=depth, timestamp=time.time(), source="realsense")

    def release(self) -> None:
        if self._pipeline is not None:
            self._pipeline.stop()
            self._pipeline = None
            self._available = False


def load_image(path: Path) -> FrameBundle:
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"Could not load image: {path}")
    depth_path = path.with_name(path.stem + "_depth.png")
    depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED) if depth_path.exists() else None
    return FrameBundle(rgb=image, depth=depth, source="file")

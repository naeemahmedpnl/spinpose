"""Generate placeholder test images when no real photos available."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from config import IMAGES_DIR


def make_placeholder(name: str, color: tuple, label: str) -> None:
    img = np.full((720, 480, 3), color, dtype=np.uint8)
    cv2.putText(
        img, label, (40, 360),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2,
    )
    cv2.putText(
        img, "Replace with real photo", (40, 400),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1,
    )
    path = IMAGES_DIR / name
    cv2.imwrite(str(path), img)
    print(f"Created placeholder: {path}")


if __name__ == "__main__":
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    make_placeholder("front_test.jpg", (180, 200, 220), "FRONT VIEW")
    make_placeholder("side_test.jpg", (200, 210, 180), "SIDE VIEW")
    make_placeholder("back_test.jpg", (210, 190, 200), "BACK VIEW")
    make_placeholder("adams_test.jpg", (190, 210, 200), "ADAMS BEND")

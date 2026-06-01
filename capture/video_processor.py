"""Process demo videos frame-by-frame with SpinePose."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2

from analysis.metrics_2d import Metrics2D
from config import OUTPUT_DIR, VIDEOS_DIR
from detection.spinpose_runner import DetectionResult, SpinePoseRunner
from output.visualizer import draw_pose


def process_video(
    video_path: Path,
    output_path: Optional[Path] = None,
    max_frames: int = 0,
    sample_every: int = 5,
) -> Path:
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    runner = SpinePoseRunner()
    metrics_2d = Metrics2D()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if max_frames <= 0 and total_frames > 0:
        max_frames = total_frames
    elif max_frames <= 0:
        max_frames = 10_000

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if output_path is None:
        output_path = OUTPUT_DIR / f"{video_path.stem}_overlay.mp4"

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"avc1"),
            fps,
            (width, height),
        )

    frame_idx = 0
    written = 0
    last_detection: Optional[DetectionResult] = None
    print(f"Processing: {video_path.name} ({width}x{height} @ {fps:.0f}fps)")

    while written < max_frames:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_idx % sample_every == 0 or last_detection is None:
            detection = runner.predict(frame)
            if detection.num_keypoints > 0:
                last_detection = detection

        if last_detection is not None and last_detection.num_keypoints > 0:
            vis = draw_pose(frame, last_detection)
            m = metrics_2d.compute_all(last_detection, view="front")
            available = [x for x in m if x.available]
            if available:
                label = available[0]
                cv2.putText(
                    vis,
                    f"{label.name}: {label.value:.1f}{label.unit}",
                    (10, height - 12),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1,
                )
        else:
            vis = frame

        writer.write(vis)
        written += 1
        frame_idx += 1

    cap.release()
    writer.release()
    print(f"Saved: {output_path} ({written} frames)")
    return output_path


def process_all_videos() -> None:
    if not VIDEOS_DIR.exists():
        print(f"No videos in {VIDEOS_DIR}. Run: python scripts/download_dataset.py")
        return

    videos = sorted(VIDEOS_DIR.glob("*.mp4")) + sorted(VIDEOS_DIR.glob("*.mov"))
    if not videos:
        print(f"No .mp4/.mov files in {VIDEOS_DIR}")
        return

    for video in videos:
        process_video(video)

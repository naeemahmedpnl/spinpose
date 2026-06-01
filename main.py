"""SpinePose Client Demo — entry point."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

from analysis.metrics_2d import Metrics2D
from analysis.metrics_3d import Metrics3D
from capture.camera import CameraCapture, DepthCapture, load_image
from capture.quality_gate import QualityGate
from config import ANNOTATIONS_DIR, DEMO_DATA_DIR, DEVICE, IMAGES_DIR, OUTPUT_DIR, VIDEOS_DIR
from detection.spinpose_runner import SpinePoseRunner
from output.report_generator import ReportGenerator
from output.visualizer import draw_pose

POSE_SEQUENCE = ["front", "side", "back", "adams"]


def process_image(
    image_path: Path,
    view: str = "front",
    save_report: bool = True,
    runner: SpinePoseRunner | None = None,
) -> None:
    print(f"\n📸 Processing: {image_path} (view={view})")
    bundle = load_image(image_path)
    quality_gate = QualityGate()
    quality = quality_gate.evaluate(bundle.rgb)
    print(f"   Quality: {quality.summary()}")
    for msg in quality.messages:
        print(f"   → {msg}")

    if runner is None:
        runner = SpinePoseRunner()
    print(f"   Backend: {runner.backend} | Device: {DEVICE}")

    detection = runner.predict(bundle.rgb)
    print(f"   Keypoints detected: {detection.num_keypoints}")

    metrics_2d = Metrics2D().compute_all(detection, view=view)
    metrics_3d = Metrics3D().compute_all(detection, depth=bundle.depth)

    print("\n   📊 2D Metrics:")
    for m in metrics_2d:
        if m.available:
            print(f"      • {m.name}: {m.value:.1f} {m.unit} [{m.status}]")
        else:
            print(f"      • {m.name}: unavailable — {m.description}")

    print("\n   📊 3D Metrics:")
    for m in metrics_3d:
        status = f"{m.value:.1f} {m.unit}" if m.available else "N/A (no depth)"
        print(f"      • {m.name}: {status} [{m.status}]")

    vis = draw_pose(bundle.rgb, detection)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    overlay_path = OUTPUT_DIR / f"{image_path.stem}_overlay.jpg"
    cv2.imwrite(str(overlay_path), vis)
    print(f"\n   ✅ Overlay saved: {overlay_path}")

    if save_report:
        report_path = ReportGenerator().generate_html(
            metrics_2d=metrics_2d,
            metrics_3d=metrics_3d,
            quality=quality,
            backend=detection.backend,
            view=view,
            image_path=overlay_path.name,
        )
        print(f"   ✅ Report saved: {report_path}")


def run_live_demo(use_depth: bool = False) -> None:
    print("\n🎥 Live Demo — press SPACE to capture pose, Q to quit")
    print(f"   Poses: {' → '.join(POSE_SEQUENCE)}")
    print(f"   Device: {DEVICE}")

    runner = SpinePoseRunner()
    quality_gate = QualityGate()
    metrics_2d = Metrics2D()
    metrics_3d = Metrics3D()
    pose_index = 0

    if use_depth and DepthCapture.is_available():
        depth_cap = DepthCapture()
        depth_cap.open()
        print("   Depth: Intel RealSense connected ✅")
    else:
        depth_cap = None
        if use_depth:
            print("   ⚠️  RealSense not available — RGB-only mode")
        print("   Depth: Not available (MacBook camera = RGB only)")

    with CameraCapture() as camera:
        while True:
            bundle = camera.read()
            detection = runner.predict(bundle.rgb)
            vis = draw_pose(bundle.rgb, detection)

            view = POSE_SEQUENCE[min(pose_index, len(POSE_SEQUENCE) - 1)]
            cv2.putText(
                vis,
                f"Pose: {view.upper()} | SPACE=capture | Q=quit",
                (10, vis.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )
            cv2.imshow("SpinePose Demo", vis)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" "):
                quality = quality_gate.evaluate(bundle.rgb)
                depth = None
                if depth_cap:
                    depth_bundle = depth_cap.read()
                    depth = depth_bundle.depth

                m2d = metrics_2d.compute_all(detection, view=view)
                m3d = metrics_3d.compute_all(detection, depth=depth)

                OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
                ts = time.strftime("%Y%m%d_%H%M%S")
                img_path = OUTPUT_DIR / f"capture_{view}_{ts}.jpg"
                cv2.imwrite(str(img_path), vis)

                print(f"\n✅ Captured {view}: {quality.summary()}")
                for m in m2d:
                    if m.available:
                        print(f"   {m.name}: {m.value:.1f} {m.unit}")

                ReportGenerator().generate_html(
                    metrics_2d=m2d,
                    metrics_3d=m3d,
                    quality=quality,
                    backend=detection.backend,
                    view=view,
                    image_path=img_path.name,
                )
                pose_index = min(pose_index + 1, len(POSE_SEQUENCE) - 1)

    cv2.destroyAllWindows()
    if depth_cap:
        depth_cap.release()


def run_batch_demo() -> None:
    """Process all images in demo_data/images/."""
    if not IMAGES_DIR.exists():
        print(f"No test images in {IMAGES_DIR}")
        print("Add front_test.jpg, side_test.jpg, back_test.jpg, adams_test.jpg")
        return

    view_map = {
        "front": "front",
        "side": "side",
        "back": "back",
        "adams": "adams",
    }
    images = sorted(IMAGES_DIR.rglob("*.jpg")) + sorted(IMAGES_DIR.rglob("*.png"))
    # Prefer real dataset aliases at top level, skip duplicate nested copies
    top_level = {p.name for p in IMAGES_DIR.glob("*.jpg")}
    images = [p for p in images if not (p.parent.name == "coco_val" and p.name in top_level)]
    if not images:
        print(f"No images found in {IMAGES_DIR}")
        return

    runner = SpinePoseRunner()
    print(f"Backend: {runner.backend} | Device: {DEVICE}")

    for img in images:
        view = "front"
        for key, v in view_map.items():
            if key in img.stem.lower():
                view = v
                break
        process_image(img, view=view, runner=runner)


def run_download_data() -> None:
    import subprocess

    script = Path(__file__).parent / "scripts" / "download_dataset.py"
    subprocess.run([sys.executable, str(script)], check=True)


def run_video_demo(path: Path | None = None) -> None:
    from capture.video_processor import process_all_videos, process_video

    if path:
        process_video(path)
    else:
        process_all_videos()


def main() -> None:
    parser = argparse.ArgumentParser(description="SpinePose Client Demo")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("live", help="Live camera demo with pose sequence")
    sub.add_parser("batch", help="Process all demo_data/images/")
    sub.add_parser("api", help="Start FastAPI server on :8000")
    sub.add_parser("download-data", help="Download COCO images + sample videos")

    vid_parser = sub.add_parser("video", help="Process demo video(s)")
    vid_parser.add_argument("path", type=Path, nargs="?", default=None)

    img_parser = sub.add_parser("image", help="Process a single image")
    img_parser.add_argument("path", type=Path)
    img_parser.add_argument("--view", default="front", choices=POSE_SEQUENCE)

    args = parser.parse_args()

    if args.command == "live":
        run_live_demo(use_depth=False)
    elif args.command == "batch":
        run_batch_demo()
    elif args.command == "download-data":
        run_download_data()
    elif args.command == "video":
        if args.path and not args.path.exists():
            print(f"File not found: {args.path}")
            sys.exit(1)
        run_video_demo(args.path)
    elif args.command == "image":
        if not args.path.exists():
            print(f"File not found: {args.path}")
            sys.exit(1)
        process_image(args.path, view=args.view)
    elif args.command == "api":
        import uvicorn

        print(f"Starting API on http://127.0.0.1:8000 (device={DEVICE})")
        uvicorn.run("api.server:app", host="127.0.0.1", port=8000, reload=False)
    else:
        parser.print_help()
        print("\nQuick start:")
        print("  python main.py live      # MacBook camera demo")
        print("  python main.py batch     # Process test images")
        print("  python main.py video     # Process demo videos")
        print("  python main.py download-data  # Fetch COCO + Pexels samples")
        print("  python main.py api       # REST API")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Download real demo images (COCO / SpineTrack) and sample videos."""

from __future__ import annotations

import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import DEMO_DATA_DIR, IMAGES_DIR, VIDEOS_DIR

ANNOTATIONS_DIR = DEMO_DATA_DIR / "annotations"
COCO_VAL_DIR = IMAGES_DIR / "coco_val"
SPINETRACK_ANNOTATIONS_URL = (
    "https://huggingface.co/datasets/saifkhichi96/spinetrack/resolve/main/annotations.zip"
)
COCO_VAL2017_JSON_URL = (
    "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
)
COCO_IMAGE_BASE = "http://images.cocodataset.org/val2017/"

# Free sample videos (direct CDN)
SAMPLE_VIDEOS = [
    {
        "name": "person_walking_front.mp4",
        "url": "https://storage.googleapis.com/gtv-videos-bucket/sample/ForBiggerJoyrides.mp4",
        "description": "Sample clip 1 (Google demo reel)",
    },
    {
        "name": "person_standing_side.mp4",
        "url": "https://storage.googleapis.com/gtv-videos-bucket/sample/ForBiggerBlazes.mp4",
        "description": "Sample clip 2 (Google demo reel)",
    },
]


def download_file(url: str, dest: Path, label: str = "") -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  skip (exists): {dest.name}")
        return
    print(f"  downloading {label or dest.name} ...")
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (SpinePose-Demo/1.0)"},
    )
    with urllib.request.urlopen(request, timeout=120) as response, open(dest, "wb") as out:
        shutil.copyfileobj(response, out)
    print(f"  saved: {dest}")


def load_coco_annotations() -> Tuple[List[dict], Dict[int, dict]]:
    """Load SpineTrack val2017 or fallback COCO keypoints JSON."""
    candidates = [
        ANNOTATIONS_DIR / "person_keypoints_val2017.json",
        ANNOTATIONS_DIR / "annotations" / "person_keypoints_val2017.json",
    ]
    spinetrack_json = next((p for p in candidates if p.exists()), candidates[0])

    if not spinetrack_json.exists():
        zip_path = ANNOTATIONS_DIR / "spinetrack_annotations.zip"
        download_file(SPINETRACK_ANNOTATIONS_URL, zip_path, "SpineTrack annotations.zip")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(ANNOTATIONS_DIR)
        spinetrack_json = next((p for p in candidates if p.exists()), None)
        if spinetrack_json is None or not spinetrack_json.exists():
            spinetrack_json = ANNOTATIONS_DIR / "person_keypoints_val2017.json"
            download_file(COCO_VAL2017_JSON_URL, spinetrack_json, "COCO val2017 keypoints")

    with open(spinetrack_json, encoding="utf-8") as f:
        data = json.load(f)

    images = data["images"]
    image_by_id = {img["id"]: img for img in images}
    return images, image_by_id


def keypoint_score(ann: dict) -> float:
    """Higher = more visible body keypoints (COCO 17 body joints)."""
    kpts = ann.get("keypoints", [])
    visible = sum(1 for i in range(2, len(kpts), 3) if kpts[i] > 0)
    area = ann.get("bbox", [0, 0, 0, 0])
    bbox_area = float(area[2] * area[3]) if len(area) == 4 else 0.0
    return visible * 10 + min(bbox_area / 1000, 500)


def guess_view(ann: dict) -> str:
    """Rough view label from COCO 17 keypoints."""
    kpts = ann.get("keypoints", [])

    def pt(idx: int) -> Tuple[float, float] | None:
        base = idx * 3
        if kpts[base + 2] <= 0:
            return None
        return kpts[base], kpts[base + 1]

    ls, rs = pt(5), pt(6)  # shoulders
    nose = pt(0)
    if not ls or not rs:
        return "front"

    shoulder_span = abs(ls[0] - rs[0])
    shoulder_drop = abs(ls[1] - rs[1])
    if shoulder_span < 40 and shoulder_drop < 30:
        return "side"
    if nose and ls[0] < nose[0] < rs[0]:
        return "front"
    return "front"


def download_coco_images(max_images: int = 16) -> List[dict]:
    candidates = [
        ANNOTATIONS_DIR / "person_keypoints_val2017.json",
        ANNOTATIONS_DIR / "annotations" / "person_keypoints_val2017.json",
    ]
    spinetrack_json = next(p for p in candidates if p.exists())
    with open(spinetrack_json, encoding="utf-8") as f:
        data = json.load(f)

    image_by_id = {img["id"]: img for img in data["images"]}
    person_anns = [a for a in data["annotations"] if a.get("category_id") == 1]
    person_anns.sort(key=keypoint_score, reverse=True)

    COCO_VAL_DIR.mkdir(parents=True, exist_ok=True)
    manifest: List[dict] = []
    seen_files: set[str] = set()

    for ann in person_anns:
        if len(manifest) >= max_images:
            break
        img_info = image_by_id.get(ann["image_id"])
        if not img_info:
            continue
        file_name = img_info["file_name"]
        if file_name in seen_files:
            continue

        dest = COCO_VAL_DIR / file_name
        url = COCO_IMAGE_BASE + file_name
        try:
            download_file(url, dest, file_name)
        except Exception as exc:
            print(f"  failed {file_name}: {exc}")
            continue

        seen_files.add(file_name)
        view = guess_view(ann)
        entry = {
            "file": f"coco_val/{file_name}",
            "coco_id": img_info["id"],
            "view_guess": view,
            "visible_keypoints": int(keypoint_score(ann) // 10),
            "source": "COCO val2017 / SpineTrack annotations",
            "license": "COCO Terms of Use — research/non-commercial",
        }
        manifest.append(entry)

    return manifest


def create_pose_aliases(manifest: List[dict]) -> None:
    """Copy best picks to front/side/back/adams test filenames."""
    used: set[str] = set()
    by_view: Dict[str, dict] = {}
    for item in manifest:
        view = item["view_guess"]
        if view not in by_view:
            by_view[view] = item

    def take(item: dict | None) -> dict | None:
        if item is None:
            return None
        if item["file"] in used:
            return None
        used.add(item["file"])
        return item

    def next_unused() -> dict | None:
        for item in manifest:
            if item["file"] not in used:
                used.add(item["file"])
                return item
        return None

    aliases = {
        "front_test.jpg": take(by_view.get("front")) or next_unused(),
        "side_test.jpg": take(by_view.get("side")) or next_unused(),
        "back_test.jpg": next_unused(),
        "adams_test.jpg": next_unused(),
    }

    for alias, item in aliases.items():
        if not item:
            continue
        src = IMAGES_DIR / item["file"]
        dst = IMAGES_DIR / alias
        if src.exists():
            shutil.copy2(src, dst)
            print(f"  alias: {alias} <- {item['file']}")


def create_slideshow_video(manifest: List[dict], name: str = "coco_pose_sequence.mp4") -> dict | None:
    """Build a demo video from downloaded COCO person frames."""
    frames: List[np.ndarray] = []
    for item in manifest[:8]:
        path = IMAGES_DIR / item["file"]
        img = cv2.imread(str(path))
        if img is None:
            continue
        h, w = img.shape[:2]
        scale = 720 / max(h, w)
        nw, nh = int(w * scale), int(h * scale)
        resized = cv2.resize(img, (nw, nh))
        canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
        y0 = (720 - nh) // 2
        x0 = (1280 - nw) // 2
        canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
        for _ in range(15):
            frames.append(canvas.copy())

    if len(frames) < 10:
        return None

    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    out = VIDEOS_DIR / name
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"avc1"), 30.0, (1280, 720))
    if not writer.isOpened():
        writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (1280, 720))
    for frame in frames:
        writer.write(frame)
    writer.release()
    print(f"  created slideshow: {out.name} ({len(frames)} frames)")
    return {
        "file": f"videos/{name}",
        "description": "Slideshow from COCO val2017 person images",
        "source": "Generated from COCO images in demo_data",
        "license": "COCO Terms of Use",
    }
def download_videos(image_manifest: List[dict]) -> List[dict]:
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    manifest: List[dict] = []
    for video in SAMPLE_VIDEOS:
        dest = VIDEOS_DIR / video["name"]
        try:
            download_file(video["url"], dest, video["name"])
            manifest.append(
                {
                    "file": f"videos/{video['name']}",
                    "description": video["description"],
                    "source": "Google sample videos bucket",
                    "license": "Free sample media",
                }
            )
        except Exception as exc:
            print(f"  video failed {video['name']}: {exc}")

    slideshow = create_slideshow_video(image_manifest)
    if slideshow:
        manifest.append(slideshow)
    return manifest


def write_manifest(image_manifest: List[dict], video_manifest: List[dict]) -> None:
    manifest_path = DEMO_DATA_DIR / "dataset_manifest.json"
    payload = {
        "images": image_manifest,
        "videos": video_manifest,
        "notes": [
            "Images from COCO val2017 via SpineTrack annotations.",
            "Videos: external samples + COCO slideshow.",
            "For clinical demo, replace with your own captured poses.",
        ],
    }
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nManifest: {manifest_path}")


def main() -> None:
    print("Downloading real demo dataset...")
    print("\n[1/3] Annotations")
    load_coco_annotations()

    print("\n[2/3] COCO val2017 person images")
    image_manifest = download_coco_images(max_images=16)
    create_pose_aliases(image_manifest)

    print("\n[3/3] Sample videos")
    video_manifest = download_videos(image_manifest)

    write_manifest(image_manifest, video_manifest)
    print(f"\nDone: {len(image_manifest)} images, {len(video_manifest)} videos")
    print(f"  images -> {IMAGES_DIR}")
    print(f"  videos -> {VIDEOS_DIR}")


if __name__ == "__main__":
    main()

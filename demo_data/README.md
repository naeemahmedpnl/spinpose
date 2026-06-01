# Demo Dataset

Real sample data for SpinePose client demo.

## Download (recommended)

```bash
source venv/bin/activate
python main.py download-data
```

This fetches:

| Type | Source | Count |
|------|--------|-------|
| Images | COCO val2017 (via SpineTrack annotations) | 16 |
| Pose aliases | `front_test.jpg`, `side_test.jpg`, etc. | 4 |
| Videos | Pexels (free license) | 3 |

## Folder layout

```
demo_data/
├── annotations/          # SpineTrack / COCO keypoint JSON
├── images/
│   ├── coco_val/         # Real COCO person images
│   ├── front_test.jpg    # Best front-like pose (auto-picked)
│   ├── side_test.jpg
│   ├── back_test.jpg
│   └── adams_test.jpg
├── videos/
│   ├── person_walking_front.mp4
│   ├── person_standing_side.mp4
│   └── person_pose_studio.mp4
└── dataset_manifest.json
```

## Run on dataset

```bash
# All images (aliases + coco_val)
python main.py batch

# All videos → output/results/*_overlay.mp4
python main.py video

# Single video
python main.py video demo_data/videos/person_walking_front.mp4
```

## Full SpineTrack dataset (optional)

For research / accuracy testing (~19 GB images):

```bash
wget https://huggingface.co/datasets/saifkhichi96/spinetrack/resolve/main/images.zip
```

License: CC-BY-NC-4.0 (SpinePose / SpineTrack — non-commercial).

## Replace with your own captures

For client demo, swap alias files with your own photos:
- Plain wall background, 2.5m distance, 4 poses (front/side/back/adams)

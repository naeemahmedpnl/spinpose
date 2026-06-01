# Demo Test Data

Place your test photos here for batch demo (`python main.py batch`).

## Required poses (minimum 4 photos)

| File | Pose | Instructions |
|------|------|--------------|
| `front_test.jpg` | Front view | Stand facing camera, arms relaxed |
| `side_test.jpg` | Side view | Stand 90° to camera |
| `back_test.jpg` | Back view | Back to camera |
| `adams_test.jpg` | Adams bend | Forward bend ~90° (scoliosis screen) |

## Capture tips

- Plain white/light grey wall background
- Even lighting, no side shadows
- Camera ~90cm height, person ~2.5m away
- Tight clothing, barefoot, hair tied back

## Videos (optional)

Place short clips in `../videos/`:
- `front_pose.mp4`
- `side_pose.mp4`

## Depth maps (RealSense only)

If using Intel RealSense D435i, save 16-bit depth PNGs in `../depth_maps/`:
- `front_depth.png`
- `side_depth.png`

Pair with matching RGB images for 3D metrics.

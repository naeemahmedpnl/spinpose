"""Central configuration for SpinePose demo."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DEMO_DATA_DIR = PROJECT_ROOT / "demo_data"
IMAGES_DIR = DEMO_DATA_DIR / "images"
VIDEOS_DIR = DEMO_DATA_DIR / "videos"
ANNOTATIONS_DIR = DEMO_DATA_DIR / "annotations"
DEPTH_DIR = DEMO_DATA_DIR / "depth_maps"
OUTPUT_DIR = PROJECT_ROOT / "output" / "results"

# SpinePose model settings
SPINEPOSE_MODE = "medium"  # xlarge | large | medium | small
SPINEPOSE_MODEL_VERSION = "v2"
USE_SPINE_ONLY = False  # reserved for CLI flag

# Camera
CAMERA_INDEX = 0
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CAPTURE_DISTANCE_M = 2.5

# Quality gate thresholds
MIN_BRIGHTNESS = 60
MAX_BRIGHTNESS = 220
MIN_SHARPNESS = 80.0
MIN_PERSON_AREA_RATIO = 0.15

# Device: auto-detect MPS (M1), CUDA, or CPU
def get_device() -> str:
    try:
        import torch

        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    return "cpu"


DEVICE = get_device()

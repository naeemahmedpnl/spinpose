#!/bin/bash
# SpinePose Demo — MacBook M1 setup script
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

echo "🦴 SpinePose Client Demo — Setup"
echo "================================"

# Check Python
if command -v python3.10 &>/dev/null; then
    PYTHON=python3.10
elif command -v python3 &>/dev/null; then
    PYTHON=python3
else
    echo "❌ Python 3 not found. Install: brew install python@3.10"
    exit 1
fi

echo "Using: $($PYTHON --version)"

# Create venv
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    $PYTHON -m venv venv
fi

source venv/bin/activate
export MPLCONFIGDIR="$SCRIPT_DIR/.matplotlib"
mkdir -p "$MPLCONFIGDIR"
pip install --upgrade pip

# PyTorch with MPS (Apple Silicon)
echo "Installing PyTorch (Apple MPS support)..."
pip install torch torchvision

echo "Installing project dependencies..."
pip install -r requirements.txt

# Create demo data dirs
mkdir -p demo_data/images demo_data/videos demo_data/depth_maps
mkdir -p output/results

# Optional: SpinePose weights download test
echo ""
echo "Testing SpinePose import..."
python -c "
try:
    from spinepose import SpinePoseEstimator
    print('✅ spinepose package OK')
except Exception as e:
    print(f'⚠️  spinepose not available: {e}')
    print('   Demo will use MediaPipe fallback')
"

echo ""
echo "✅ Setup complete!"
echo ""
echo "Activate environment:"
echo "  source venv/bin/activate"
echo ""
echo "Run demo:"
echo "  python main.py live       # Live camera"
echo "  python main.py batch      # Test images"
echo "  python main.py api        # REST API :8000"
echo ""
echo "Add test photos to demo_data/images/:"
echo "  front_test.jpg, side_test.jpg, back_test.jpg, adams_test.jpg"

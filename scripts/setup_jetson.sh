#!/usr/bin/env bash
set -euo pipefail

echo "=== [1/4] Updating apt package lists ==="
sudo apt-get update

echo "=== [2/4] Installing JetPack 6 (CUDA, cuDNN, TensorRT) ==="
sudo apt-get install -y nvidia-jetpack

echo "=== [3/4] Installing camera, build, and Python tools ==="
sudo apt-get install -y \
    cmake ninja-build v4l-utils curl \
    python3-pip python3-opencv python3-numpy

echo "=== [4/4] Adding CUDA to ~/.bashrc if missing ==="
if ! grep -q '/usr/local/cuda/bin' ~/.bashrc; then
    {
        echo ''
        echo '# CUDA (JetPack 6)'
        echo 'export PATH=/usr/local/cuda/bin:$PATH'
        echo 'export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}'
    } >> ~/.bashrc
fi

echo ""
echo "=== Setup complete! Verification ==="
/usr/local/cuda/bin/nvcc --version 2>/dev/null || echo "Run 'source ~/.bashrc' to use nvcc"
python3 -c "import cv2, numpy; print('Python OpenCV:', cv2.__version__, 'NumPy:', numpy.__version__)"
v4l2-ctl --version 2>/dev/null | head -n 1 || true

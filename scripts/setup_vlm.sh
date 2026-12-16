#!/usr/bin/env bash
set -euo pipefail

export PATH=/usr/local/cuda/bin:$PATH
MODEL_DIR="${1:-$HOME/EventCamera/models/vlm}"
LLAMA_DIR="${2:-$HOME/llama.cpp}"

mkdir -p "$MODEL_DIR"
cd "$MODEL_DIR"

echo "=== [1/2] Downloading Qwen3.5-4B (Q4_K_M + mmproj-Q8_0) ==="
if [ ! -f Qwen3.5-4B-Q4_K_M.gguf ]; then
    curl -fL --progress-bar \
      "https://hf-mirror.com/ggml-org/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q4_K_M.gguf" \
      -o Qwen3.5-4B-Q4_K_M.gguf
fi
if [ ! -f mmproj-Qwen3.5-4B-Q8_0.gguf ]; then
    curl -fL --progress-bar \
      "https://hf-mirror.com/ggml-org/Qwen3.5-4B-GGUF/resolve/main/mmproj-Qwen3.5-4B-Q8_0.gguf" \
      -o mmproj-Qwen3.5-4B-Q8_0.gguf
fi

echo "=== [2/2] Building llama.cpp (llama-server) with CUDA 12.6 (sm_87) ==="
if [ ! -d "$LLAMA_DIR" ]; then
    git clone --depth 1 https://github.com/ggml-org/llama.cpp "$LLAMA_DIR"
fi
cd "$LLAMA_DIR"
cmake -B build -G Ninja \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES=87 \
    -DLLAMA_CURL=OFF \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build build --target llama-server -j"$(nproc)"

ls -lh "$MODEL_DIR" "$LLAMA_DIR/build/bin/llama-server"

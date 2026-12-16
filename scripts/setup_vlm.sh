#!/usr/bin/env bash
set -euo pipefail

export PATH=/usr/local/cuda/bin:$PATH
MODEL_DIR="${1:-$HOME/EventCamera/models/vlm}"
LLAMA_DIR="${2:-$HOME/llama.cpp}"

mkdir -p "$MODEL_DIR"
cd "$MODEL_DIR"

echo "=== [1/2] Downloading Qwen3.5-2B (Q4_K_M + mmproj-F16) ==="
base="${HF_ENDPOINT:-https://hf-mirror.com}/unsloth/Qwen3.5-2B-GGUF/resolve/f6d5376be1edb4d416d56da11e5397a961aca8ae"
download_model() {
    local remote=$1 name=$2 digest=$3
    if [[ -f "$name" ]] && echo "$digest  $name" | sha256sum --check --status; then
        return 0
    fi
    curl -fL --retry 3 --progress-bar "$base/$remote" -o "$name.part"
    echo "$digest  $name.part" | sha256sum --check
    mv -- "$name.part" "$name"
}
download_model Qwen3.5-2B-Q4_K_M.gguf Qwen3.5-2B-Q4_K_M.gguf aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223
download_model mmproj-F16.gguf mmproj-Qwen3.5-2B-F16.gguf 7035e9cb8d7c6a9681d07eef9a364783e86ea4cd73faab2eabb4f43a101830c7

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

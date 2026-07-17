#!/bin/bash
# Convert GRPO safetensors → GGUF Q4_K_M → upload to HF
# Usage: bash convert_gguf.sh [model_dir] [version_tag]
set -e
MODEL_DIR="${1:-/workspace/grpo_final_v8}"
VERSION_TAG="${2:-v8}"
LLAMA_DIR="/workspace/llama.cpp"
GGUF_OUT="/workspace/qwen35-4b-ariadna-grpo-${VERSION_TAG}.Q4_K_M.gguf"
HF_REPO="Rob1234567/qwen3.5-4b-ariadna-grpo-v1-gguf"
HF_FILENAME="qwen35-4b-ariadna-grpo-${VERSION_TAG}.Q4_K_M.gguf"

echo "=== GRPO ${VERSION_TAG} GGUF Conversion ==="
echo "Model: $MODEL_DIR"
echo "Output: $GGUF_OUT"

# Fix config for llama.cpp
python3 -c "
import json
with open('$MODEL_DIR/config.json') as f:
    cfg = json.load(f)
cfg['mtp_num_hidden_layers'] = 0
with open('$MODEL_DIR/config.json', 'w') as f:
    json.dump(cfg, f, indent=2)
print('Config fixed: mtp_num_hidden_layers=0')
"

# Clone llama.cpp if needed
if [ ! -d "$LLAMA_DIR" ]; then
    echo "Cloning llama.cpp..."
    git clone --depth 1 https://github.com/ggerganov/llama.cpp.git "$LLAMA_DIR"
    cd "$LLAMA_DIR"
    cmake -B build -DGGML_CUDA=ON
    cmake --build build --config Release -j$(nproc)
fi

# Convert safetensors → f16
echo "Converting safetensors → f16..."
python3 "$LLAMA_DIR/convert_hf_to_gguf.py" "$MODEL_DIR" --outtype f16 --outfile "/workspace/model_f16_${VERSION_TAG}.gguf"

# Quantize Q4_K_M
echo "Quantizing Q4_K_M..."
"$LLAMA_DIR/build/bin/llama-quantize" "/workspace/model_f16_${VERSION_TAG}.gguf" "$GGUF_OUT" Q4_K_M

ls -lh "$GGUF_OUT"

# Upload to HF
if [ -f /tmp/auth_data ]; then
    TOKEN=$(cat /tmp/auth_data)
    echo "Uploading $HF_FILENAME to $HF_REPO..."
    python3 -c "
from huggingface_hub import HfApi, login
login(token='$TOKEN')
api = HfApi()
api.upload_file(path_or_fileobj='$GGUF_OUT', path_in_repo='$HF_FILENAME', repo_id='$HF_REPO', commit_message='GRPO ${VERSION_TAG} GGUF Q4_K_M — concept explanation')
print('Upload complete!')
"
fi

echo "=== DONE ==="

#!/bin/bash
# Muse Glimmer 1.5 30B (INT4, from its maker) on 4x MI100 (gfx908).
#   Text and up to 4 images per request. Context: 524288 tokens per request.
# Usage: [MODEL=/local/dir] [PORT=8000] scripts/serve_muse_glimmer_1_5.sh [extra vllm args]
#   Download first: hf download meta-models/Muse-Glimmer-1.5-30B-INT4
# Sampling values of the maker: temperature 1.0, top_p 0.95, top_k 64 (the server takes them from the model files).
# Low temperatures make the model repeat itself while it thinks.
# State 2027-01-01: these settings run every day on our cards, but image 1.1.0 has not been started with them yet.
set -euo pipefail
IMG=${IMG:-btbtyler09/vllm-rocm-gfx908:1.1.0}
MODEL=${MODEL:-meta-models/Muse-Glimmer-1.5-30B-INT4}; PORT=${PORT:-8000}; NAME=${NAME:-muse-glimmer}
MOUNT=(-v "${HF_CACHE:-$HOME/.cache/huggingface}":/root/.cache/huggingface)
[ -d "$MODEL" ] && MOUNT+=(-v "$MODEL":"$MODEL":ro)
docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run -d --name "$NAME" ${DOCKER_EXTRA:-} --network=host --ipc=host --group-add=video --cap-add=SYS_PTRACE \
  --security-opt seccomp=unconfined --device=/dev/kfd --device=/dev/dri "${MOUNT[@]}" \
  "$IMG" vllm serve "$MODEL" --served-model-name muse-glimmer-1.5 --port "$PORT" \
    --tensor-parallel-size 4 --attention-backend TRITON_ATTN --kv-cache-dtype bfloat16 \
    --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --max-model-len "${MAX_LEN:-524288}" --max-num-seqs 32 --max-num-batched-tokens 2048 --gpu-memory-utilization 0.85 \
    --limit-mm-per-prompt '{"image":4,"video":0}' \
    --reasoning-parser muse_glimmer --tool-call-parser muse_glimmer --enable-auto-tool-choice "$@"
echo "started $NAME on :$PORT; ready when this answers: curl -sf localhost:$PORT/health"

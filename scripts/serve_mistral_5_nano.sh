#!/bin/bash
# Mistral 5 Nano (NemoChonk Nano 95B-A7B preview, the maker's own 4-bit files) on 4x MI100 (gfx908).
#   Text and tools. Context: 524288 tokens per request.
# Usage: [MODEL=/local/dir] [PORT=8000] scripts/serve_mistral_5_nano.sh [extra vllm args]
#   Download first: hf download mistralai/NemoChonk-Nano-95B-A7B-Preview
#   Add --kv-offloading-size 64 to keep old conversations in 64 GB of host memory.
# Sampling values of the maker: temperature 1.0, top_p 1.0, min_p 0.005, and set reasoning_effort in each request.
set -euo pipefail
IMG=${IMG:-btbtyler09/vllm-rocm-gfx908:1.1.0}
MODEL=${MODEL:-mistralai/NemoChonk-Nano-95B-A7B-Preview}; PORT=${PORT:-8000}; NAME=${NAME:-mistral-5-nano}
MOUNT=(-v "${HF_CACHE:-$HOME/.cache/huggingface}":/root/.cache/huggingface)
[ -d "$MODEL" ] && MOUNT+=(-v "$MODEL":"$MODEL":ro)
docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run -d --name "$NAME" ${DOCKER_EXTRA:-} --network=host --ipc=host --group-add=video --cap-add=SYS_PTRACE \
  --security-opt seccomp=unconfined --device=/dev/kfd --device=/dev/dri "${MOUNT[@]}" \
  "$IMG" vllm serve "$MODEL" --served-model-name mistral-5-nano --port "$PORT" \
    --config-format mistral --load-format mistral --tokenizer-mode mistral \
    --tensor-parallel-size 4 --kv-cache-dtype bfloat16 \
    --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --max-model-len "${MAX_LEN:-524288}" --max-num-seqs 32 --max-num-batched-tokens 2048 --gpu-memory-utilization 0.85 \
    --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice "$@"
echo "started $NAME on :$PORT; ready when this answers: curl -sf localhost:$PORT/health"

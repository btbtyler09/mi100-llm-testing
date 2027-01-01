#!/bin/bash
# Qwen4-35B-A3B GPTQ on 4x MI100 (gfx908), TP=4.
#   QUANT=w8 (default) | w4    btbtyler09/Qwen4-35B-A3B-GPTQ-8bit or -4bit
#                              State 2027-01-01: w8 is checked with image 1.1.0, w4 has not been started with it yet.
#   MTP=1 (default) | 0        MTP speculative decoding, 3 draft tokens. MTP=1 uses max-model-len 32768, MTP=0 65536.
# Which to use: MTP=1 is faster up to 8 users at once, MTP=0 from 16 users up (measured at 1, 2, 4, 8, 16, 32, 64, 128).
#   w4 with MTP is the fastest for one user; w8 without MTP is the fastest from 32 users up.
# Image 1.1.0 has the repair of the prefix cache. With an older image add --no-enable-prefix-caching.
# The reports were measured with v0.35.0rc0.dev-qwen4-r7rc5-serve and prefix caching off.
# Memory in the computer: about 70 GB when it runs, up to 105 GB while it starts (the n-gram table stays in host memory).
# Usage: [QUANT=w4] [MTP=0] [MODEL=/local/dir] [PORT=8000] scripts/serve_qwen4_35b_a3b.sh [extra vllm args]
set -euo pipefail
IMG=${IMG:-btbtyler09/vllm-rocm-gfx908:1.1.0}
QUANT=${QUANT:-w8}; MTP=${MTP:-1}; PORT=${PORT:-8000}; NAME=${NAME:-qwen4-35b-a3b}
case "$QUANT" in
  w8) REPO=btbtyler09/Qwen4-35B-A3B-GPTQ-8bit ;;
  w4) REPO=btbtyler09/Qwen4-35B-A3B-GPTQ-4bit ;;
  *) echo "QUANT must be w8 or w4" >&2; exit 2 ;;
esac
MODEL=${MODEL:-$REPO}
MOUNT=(-v "${HF_CACHE:-$HOME/.cache/huggingface}":/root/.cache/huggingface)
[ -d "$MODEL" ] && MOUNT+=(-v "$MODEL":"$MODEL":ro)
if [ "$MTP" = 1 ]; then
  ENVS=(--env VLLM_GFX908_GDN_FUSED_SPEC=1)
  ARGS=(--speculative-config '{"method":"qwen4_exp_mtp","num_speculative_tokens":3}' --max-model-len ${MAX_LEN:-32768})
else
  ENVS=(); ARGS=(--max-model-len ${MAX_LEN:-65536})
fi
docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run -d --name "$NAME" ${DOCKER_EXTRA:-} --network=host --ipc=host --group-add=video --cap-add=SYS_PTRACE \
  --security-opt seccomp=unconfined --device=/dev/kfd --device=/dev/dri "${ENVS[@]}" "${MOUNT[@]}" \
  "$IMG" vllm serve "$MODEL" --served-model-name qwen4-35b-a3b --port "$PORT" \
    --tensor-parallel-size 4 --dtype bfloat16 --gpu-memory-utilization 0.90 --max-num-batched-tokens 8192 \
    --attention-backend TRITON_ATTN --trust-remote-code \
    --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 "${ARGS[@]}" "$@"
echo "started $NAME ($QUANT, MTP=$MTP) on :$PORT; health: curl -sf localhost:$PORT/health"

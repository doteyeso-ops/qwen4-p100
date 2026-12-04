#!/bin/bash
# Qwen4-35B-A3B on one 16 GiB Tesla P100 (sm_60) with our LUT kernel build.
# Usage: qwen4-serve [extra llama-server args...]
set -euo pipefail
BIN=/home/user/llama-q3k/build/bin
M=/mnt/p100-data/models/qwen4/s1.gguf
MTP=/mnt/p100-data/models/qwen4/mtp.gguf
PORT=${PORT:-8110}
CTX=${CTX:-16384}
NCMOE=${NCMOE:-0}

ARGS=(
  -m "$M"
  --alias qwen4
  --host 0.0.0.0 --port "$PORT"
  -c "$CTX"
  -b 1024 -ub 512
  -np 1
  --jinja
  --reasoning off
  --no-warmup
  -ot "per_layer_token_embd=CPU"
  --flash-attn on
)
if [ "$NCMOE" != "0" ]; then ARGS+=( --n-cpu-moe "$NCMOE" ); fi
if [ "${MTP:-1}" = "1" ] && [ -f "$MTP" ]; then
  ARGS+=( --spec-type draft-mtp -md "$MTP" --spec-draft-n-max "${MTP_NMAX:-2}" --spec-draft-p-min 0.2 )
fi
exec "$BIN/llama-server" "${ARGS[@]}" "$@"

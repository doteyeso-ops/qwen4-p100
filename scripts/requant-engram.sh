#!/bin/bash
# Shrink Qwen4's 11.5 GB n-gram table so the model fits page cache on a 31 GB host.
# Why the merge: llama-quantize only loads the shard it is given, so --tensor-type never
# reaches per_layer_token_embd, which lives in shard 2.
# Run with the model server STOPPED — merge + quantize need the disk and the RAM.
set -eu
D=${D:-/mnt/p100-data/models/qwen4}
BIN=${BIN:-/home/user/llama-q3k/build/bin}
TARGET=${TARGET:-iq2_s}     # iq2_s ~6.4 GB, iq1_s ~4.0 GB

cd "$D"
mkdir -p work
"$BIN/llama-gguf-split" --merge \
  Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf work/merged.gguf

"$BIN/llama-quantize" --allow-requantize \
  --tensor-type "per_layer_token_embd=$TARGET" \
  work/merged.gguf "work/ple-$TARGET.gguf" copy

# Verify before publishing. Baseline PPL for the unmodified model: 5.0777.
"$(dirname "$0")/verify-model.sh" "work/ple-$TARGET.gguf" "$TARGET"

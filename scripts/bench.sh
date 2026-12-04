#!/bin/bash
# Reproduce the headline numbers on one 16 GB P100.
# Requires: llama-bench from the build this patch was applied to, model at $MODEL.
set -u
BIN=${BIN:-/home/user/llama-q3k/build/bin}
MODEL=${MODEL:-/mnt/p100-data/models/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}
COMMON=(-m "$MODEL" -ngl 99 --n-cpu-moe 12 -ot per_layer_token_embd=CPU -b 2048 -ub 1024)

echo "== decode + prefill at -ub 1024 (the served config) =="
$BIN/llama-bench "${COMMON[@]}" -p 2048 -n 64 -r 3 2>&1 | grep -E "pp2048|tg64"

echo "== ubatch sweep (why 1024) =="
for UB in 256 512 1024; do
  echo -n "  -ub $UB: "
  $BIN/llama-bench -m "$MODEL" -ngl 99 --n-cpu-moe 12 -ot per_layer_token_embd=CPU \
     -p 2048 -n 64 -r 2 -b 2048 -ub $UB 2>&1 | grep -oE "pp2048 *\| *[0-9.]+ ± [0-9.]+" | head -1
done

echo "== flash attention is a 35x trap =="
for FA in off on; do
  echo -n "  -fa $FA: "
  $BIN/llama-bench -m "$MODEL" -ngl 99 --n-cpu-moe 12 -ot per_layer_token_embd=CPU \
     -fa $FA -p 2048 -n 64 -r 2 -b 2048 -ub 1024 2>&1 | grep -oE "pp2048 *\| *[0-9.]+ ± [0-9.]+" | head -1
done

echo "== MTP loses (needs the mtp head next to the model) =="
echo "  control:      -ngl 99 --n-cpu-moe 14 -ub 1024          # measured 31.9 tok/s"
echo "  with MTP:     --spec-type draft-mtp -md mtp.gguf --spec-draft-n-max 2   # measured 18.0 tok/s (-44%)"

echo "== MoE LUT A/B (needs the patch; -ncmoe 14 for staging headroom) =="
echo "  off: GGML_CUDA_NO_SM60_LUT_Q4K_MOE=1  # measured 29.51 tok/s"
echo "  on:  (unset)                          # measured 32.94 tok/s (+11.6%)"

#!/bin/bash
# lut-ab.sh — paired decode comparison, LUT on vs off, with a real warm-up and N samples per arm.
# One model load per arm (loads cost ~5 min on this volume), many samples.
# The warm-up matters: without it, decode reads weights off a 700 ms-latency disk and you
# measure the disk, not the kernel.
set -u
M=${1:-/mnt/p100-data/models/qwen4/qwen4-ple-q2_0-lut.gguf}
N=${2:-12}
SAMPLES=${3:-5}
PORT=8150
BIN=/home/user/llama-q3k/build/bin/llama-server

vram() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '; }
drain() { for i in $(seq 1 40); do v=$(vram); [ "$v" -lt 250 ] && return 0; sleep 2; done; }

drain
# Both gates, because they are separate switches one letter apart:
#   GGML_CUDA_NO_SM60_LUT_Q4K      -> dense MUL_MAT   (mmvq.cu:1737)
#   GGML_CUDA_NO_SM60_LUT_Q4K_MOE  -> MoE  MUL_MAT_ID (mmvq.cu:1474)
# Testing only the _MOE arm is how the dense kernel's 5.9x regression survived a rebuild (FINDINGS §18).
for LUT in on moe-off dense-off both-off; do
  case "$LUT" in
    on)        ENV="" ;;
    moe-off)   ENV="GGML_CUDA_NO_SM60_LUT_Q4K_MOE=1" ;;
    dense-off) ENV="GGML_CUDA_NO_SM60_LUT_Q4K=1" ;;
    both-off)  ENV="GGML_CUDA_NO_SM60_LUT_Q4K=1 GGML_CUDA_NO_SM60_LUT_Q4K_MOE=1" ;;
  esac
  LOG=/tmp/ab-$LUT.log
  env $ENV $BIN -m "$M" --alias qwen4 --host 127.0.0.1 --port $PORT \
    -c 8192 -b 2048 -ub 1024 -np 1 -ngl 99 --n-cpu-moe "$N" \
    -ot per_layer_token_embd=CPU --jinja --reasoning off --no-warmup > "$LOG" 2>&1 &
  SP=$!
  ok=0
  for i in $(seq 1 90); do sleep 5; curl -sf -o /dev/null "http://127.0.0.1:$PORT/health" && { ok=1; break; }; done
  if [ "$ok" != "1" ]; then echo "lut=$LUT LOAD_FAIL"; kill -9 $SP 2>/dev/null; drain; continue; fi

  python3 - "$PORT" "$LUT" "$SAMPLES" <<'PY'
import json, statistics, sys, urllib.request
port, lut, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
def post(body, timeout=900):
    r = urllib.request.Request("http://127.0.0.1:%s/completion" % port,
                               data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=timeout).read())["timings"]
warm = open("/tmp/lp.txt").read()
post({"prompt": warm, "n_predict": 8, "temperature": 0, "cache_prompt": False})   # warm the weights
vals = []
for i in range(n):
    t = post({"prompt": "Write a short paragraph about memory bandwidth.",
              "n_predict": 64, "temperature": 0.0, "cache_prompt": True})
    vals.append(t["predicted_per_second"])
print("lut=%-3s samples=%s median=%.2f mean=%.2f" %
      (lut, " ".join("%.1f" % v for v in vals), statistics.median(vals), statistics.mean(vals)))
PY

  kill -9 $SP 2>/dev/null; wait $SP 2>/dev/null; drain
done
echo LUT_AB_DONE

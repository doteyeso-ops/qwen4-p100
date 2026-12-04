#!/bin/bash
# test-nc.sh — does one more CPU layer buy back the LUT at production context?
# At -c 32768 the repack cannot allocate ~400 MB staging and falls back to the stock
# kernel. ncmoe 13 frees roughly that much. Measure both, and report whether the
# repack actually happened, not just the speed.
set -u
BIN=/home/user/llama-q3k/build/bin/llama-server
M=${1:-/mnt/p100-data/models/qwen4/qwen4-ple-q2_0-lut.gguf}
PORT=8151

vram() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '; }
drain() { for i in $(seq 1 40); do [ "$(vram)" -lt 250 ] && return 0; sleep 2; done; }

pkill -9 -f 'llama-server -m' 2>/dev/null
sleep 5
drain

for N in 13 12; do
  LOG=/tmp/nc-$N.log
  $BIN -m "$M" --alias qwen4 --host 127.0.0.1 --port $PORT -c 32768 -b 2048 -ub 1024 \
       -np 1 -ngl 99 --n-cpu-moe "$N" -ot per_layer_token_embd=CPU \
       --jinja --reasoning off --no-warmup > "$LOG" 2>&1 &
  SP=$!
  ok=0
  for i in $(seq 1 80); do sleep 5; curl -sf -o /dev/null "http://127.0.0.1:$PORT/health" && { ok=1; break; }; done
  if [ "$ok" != "1" ]; then echo "ncmoe=$N LOAD_FAIL"; kill -9 $SP 2>/dev/null; drain; continue; fi
  V=$(vram)
  R=$(grep -c "repacked" "$LOG" || true)
  F=$(grep -c "falling back" "$LOG" || true)
  OUT=$(python3 -c '
import json, urllib.request
b = json.dumps({"prompt": "Write a short paragraph about memory bandwidth.",
                "n_predict": 64, "temperature": 0, "cache_prompt": True}).encode()
vals = []
for _ in range(4):
    r = urllib.request.Request("http://127.0.0.1:8151/completion", data=b,
                               headers={"Content-Type": "application/json"})
    vals.append(json.loads(urllib.request.urlopen(r, timeout=600).read())["timings"]["predicted_per_second"])
print(" ".join("%.2f" % v for v in vals))
')
  echo "ncmoe=$N vram=$V headroom=$((16384-V))MiB repacked=$R fallback=$F decode: $OUT"
  kill -9 $SP 2>/dev/null; wait $SP 2>/dev/null; drain
done
echo NC_TEST_DONE

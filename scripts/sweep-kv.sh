#!/bin/bash
# sweep-kv.sh — VRAM + decode as a function of n-cpu-moe and KV cache type.
# Purpose: find the config that both fits with real headroom and leaves room for the
# MoE LUT staging buffer (~400 MB), which is where the measured +11.6% lives.
set -u
M=${1:-/mnt/p100-data/models/qwen4/qwen4-ple-q2_0.gguf}
CTX=${2:-32768}
BIN=/home/user/llama-q3k/build/bin/llama-server
PORT=8140

for KV in f16 q8_0; do
  for N in 12 11 10; do
    if [ "$KV" = "f16" ]; then KVFLAGS=""; else KVFLAGS="-ctk q8_0 -ctv q8_0"; fi
    LOG=/tmp/kv-$N-$KV.log
    $BIN -m "$M" --alias qwen4 --host 127.0.0.1 --port $PORT \
      -c "$CTX" -b 2048 -ub 1024 -np 1 -ngl 99 --n-cpu-moe "$N" \
      $KVFLAGS -ot per_layer_token_embd=CPU --jinja --reasoning off --no-warmup > "$LOG" 2>&1 &
    SP=$!
    ok=0
    for i in $(seq 1 60); do sleep 5; curl -sf -o /dev/null "http://127.0.0.1:$PORT/health" && { ok=1; break; }; done
    if [ "$ok" != "1" ]; then
      echo "kv=$KV ncmoe=$N  LOAD_FAIL"
      grep -iE "error|out of memory|alloc" "$LOG" | tail -1 | cut -c1-100
      kill $SP 2>/dev/null; wait $SP 2>/dev/null; continue
    fi
    VRAM=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr -d ' MiB')
    TG=$(python3 - "$PORT" <<'PY'
import json, sys, urllib.request
p = sys.argv[1]
best = 0.0
for _ in range(2):
    b = json.dumps({"prompt": "Count from 1 to 40 slowly.", "n_predict": 48,
                    "temperature": 0, "cache_prompt": False}).encode()
    r = urllib.request.Request("http://127.0.0.1:%s/completion" % p, data=b,
                               headers={"Content-Type": "application/json"})
    try:
        t = json.loads(urllib.request.urlopen(r, timeout=600).read())["timings"]
        best = max(best, t.get("predicted_per_second", 0))
    except Exception:
        pass
print("%.2f" % best)
PY
)
    echo "kv=$KV ncmoe=$N  vram=${VRAM} MiB  headroom=$((16384-VRAM)) MiB  decode=${TG} t/s"
    kill $SP 2>/dev/null; wait $SP 2>/dev/null
    sleep 2
  done
done
echo SWEEP_KV_DONE

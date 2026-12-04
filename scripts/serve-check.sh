#!/bin/bash
# Serve v2 at a given n-cpu-moe, check 32k load, measure a real 2k prompt, report, stop.
set -u
M=${1:-/mnt/p100-data/models/qwen4/qwen4-ple-q2_0.gguf}
N=${2:-10}
CTX=${3:-32768}
PORT=${4:-8130}
BIN=/home/user/llama-q3k/build/bin/llama-server
LOG=/tmp/v2serve-$N-$CTX.log

$BIN -m "$M" --alias qwen4 --host 127.0.0.1 --port "$PORT" \
  -c "$CTX" -b 2048 -ub 1024 -np 1 -ngl 99 --n-cpu-moe "$N" \
  -ot per_layer_token_embd=CPU --jinja --reasoning off --no-warmup \
  --slot-save-path /home/user/.cache/qwen4-slots > "$LOG" 2>&1 &
SP=$!

ok=0
for i in $(seq 1 80); do
  sleep 5
  if curl -sf -o /dev/null "http://127.0.0.1:$PORT/health"; then ok=1; break; fi
done

if [ "$ok" != "1" ]; then
  echo "LOAD_FAIL ncmoe=$N ctx=$CTX"
  grep -iE "error|failed to|out of memory|alloc" "$LOG" | tail -3 | cut -c1-120
  kill $SP 2>/dev/null
  exit 1
fi

echo "LOADED ncmoe=$N ctx=$CTX vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"

python3 - "$PORT" <<'PY'
import json, sys, urllib.request
port = sys.argv[1]
prompt = "Summarise the following plainly in one sentence.\n\n" + (open("/tmp/lp.txt").read() if __import__("os").path.exists("/tmp/lp.txt") else "alpha beta gamma " * 400)
for tag, n in (("2k-ish", 16), ("short", 48)):
    body = json.dumps({"prompt": prompt if tag == "2k-ish" else "Count from 1 to 30.",
                       "n_predict": n, "temperature": 0, "cache_prompt": False}).encode()
    r = urllib.request.Request("http://127.0.0.1:%s/completion" % port, data=body,
                               headers={"Content-Type": "application/json"})
    try:
        t = json.loads(urllib.request.urlopen(r, timeout=900).read())["timings"]
        print("  %-8s prefill %6.1f t/s  decode %5.2f t/s  ttft %5.1fs  (prompt %d tok)"
              % (tag, t.get("prompt_per_second", 0), t.get("predicted_per_second", 0),
                 t.get("prompt_ms", 0) / 1000, t.get("prompt_n", 0)))
    except Exception as e:
        print("  %s ERR %s" % (tag, e))
PY

kill $SP 2>/dev/null
wait $SP 2>/dev/null
echo "STOPPED ncmoe=$N"

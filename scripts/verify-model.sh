#!/bin/bash
# Gate a requant before publishing: perplexity against a known baseline, then the task suite.
# usage: verify-model.sh <model.gguf> <tag>
# Baseline for Qwen4-35B-A3B UD-IQ4_XS on this box: PPL 5.0777 (corpus below, -c 512 -b 1 --chunks 3).
set -u
MODEL=${1:?model path}
TAG=${2:-cand}
BIN=${BIN:-/home/user/llama-q3k/build/bin}
CORPUS=${CORPUS:-/tmp/corpus.txt}
BASE_PPL=${BASE_PPL:-5.0777}

[ -f "$CORPUS" ] || { echo "need a text corpus at $CORPUS"; exit 2; }

echo "== perplexity (forced through the decode path: -b 1) =="
$BIN/llama-perplexity -m "$MODEL" -f "$CORPUS" -c 512 -b 1 -ngl 99 --n-cpu-moe 12 \
   -ot per_layer_token_embd=CPU --chunks 3 2>&1 | grep -E "Final estimate"

echo "== task suite (chat template, temp 0) =="
$BIN/llama-server -m "$MODEL" --alias qwen4 --host 127.0.0.1 --port 8116 \
  -c 16384 -b 2048 -ub 1024 -np 1 -ngl 99 --n-cpu-moe 12 -ot per_layer_token_embd=CPU \
  --jinja --reasoning off --no-warmup > /tmp/verify-$TAG.log 2>&1 &
SP=$!
for i in $(seq 1 80); do curl -sf http://127.0.0.1:8116/health >/dev/null && break; sleep 3; done
python3 - <<'PY'
import json, re, urllib.request
def ask(p, maxtok=500):
    body = json.dumps({"model":"qwen4","messages":[{"role":"user","content":p}],
                       "temperature":0,"max_tokens":maxtok}).encode()
    r = urllib.request.Request("http://127.0.0.1:8116/v1/chat/completions", data=body,
                               headers={"Content-Type":"application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=900).read())["choices"][0]["message"].get("content") or ""
def j(s):
    m = re.search(r"\{[\s\S]*\}", s)          # greedy: nested JSON must not stop at the first brace
    try: return json.loads(m.group(0)) if m else None
    except Exception: return None
res = []
c = ask("A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost? Give the amount only.")
res.append(("ball=$0.05", "0.05" in c))
c = ask("Fix this Python function. Output only the corrected function:\n\ndef avg(xs):\n    return sum(xs) / (len(xs) + 1)\n")
res.append(("avg_fix", ("len(xs)" in c) and not re.search(r"len\(xs\)\s*\+\s*1", c)))
c = ask("Output ONLY JSON with keys invoice, total, currency from: 'Invoice 4471 was issued on March 3 for 182.50 US dollars.'")
d = j(c) or {}
res.append(("json_extract", str(d.get("invoice")) == "4471" and "182.5" in str(d.get("total"))))
c = ask('Reply with ONLY JSON: {"name": "get_disk_free", "arguments": {"unit": "GB"}}')
d = j(c) or {}
res.append(("tool_call", d.get("name") == "get_disk_free" and str((d.get("arguments") or {}).get("unit","")).upper() == "GB"))
for n, ok in res: print(f"  [{'PASS' if ok else 'FAIL'}] {n}")
print(f"  SCORE {sum(1 for _,o in res if o)}/4")
PY
kill $SP 2>/dev/null; wait $SP 2>/dev/null
echo "Publish only if PPL is within a few percent of $BASE_PPL and the score is 4/4."

#!/bin/bash
# engram-probe.sh — rare-fact recall probe for the n-gram/engram table.
# PPL is nearly blind to engram damage; long-tail facts are where it shows first.
# Usage: engram-probe.sh <port> <label>   (expects a llama-server on that port)
PORT="${1:-8117}"
LABEL="${2:-run}"
URL="http://127.0.0.1:${PORT}/v1/chat/completions"

# id | question | accepted answers (lowercase, | separated)
ITEMS=(
"glass|Answer with only the name: the 1975 opera 'Einstein on the Beach' was composed by|philip glass"
"westphalia|Answer with only the number: the Peace of Westphalia in 1648 ended the ___ Years' War|thirty|30"
"from_str|In Rust's serde_json crate, which function parses a &str into a Value? Answer with only the function name|from_str"
"bulgakov|Answer with only the author's surname: who wrote the novel 'The Master and Margarita'|bulgakov"
"tungsten|Answer with only the chemical symbol: tungsten|w"
"ouaga|Answer with only the country: Ouagadougou is the capital of which country|burkina"
"goldberg|Answer with only the surname: who composed the Goldberg Variations|bach"
"defaultdict|In Python, which standard-library module provides defaultdict? Answer with only the module name|collections"
"suez|Answer with only the year: in which year did the Suez Crisis begin|1956"
"bosch|Answer with only the surname: who painted 'The Garden of Earthly Delights'|bosch"
"lumumba|Answer with only the name: who was the first Prime Minister of the independent Republic of the Congo in 1960|lumumba"
"kesselring|Answer with only the surname: which German field marshal commanded Axis forces in the Italian campaign|kesselring"
"piorkowski|Answer with only the surname: the composer of the 1905 'Prussian Requiem' libretto was|piorkowski"
"trabzon|Answer with only the city: the Empire of Trebizond had its capital at|trabzon"
"varahamihira|Answer with only the name: the 6th-century Indian astronomer who wrote the Brihat Samhita|varahamihira"
)

pass=0; total=0; detail=""
for item in "${ITEMS[@]}"; do
  IFS='|' read -r id q a1 a2 <<< "$item"
  body=$(python3 - "$q" <<'PY'
import json,sys
print(json.dumps({"model":"qwen4","messages":[{"role":"user","content":sys.argv[1]}],
 "max_tokens":24,"temperature":0,"top_k":1}))
PY
)
  ans=$(curl -s -m 180 -X POST "$URL" -H 'Content-Type: application/json' -d "$body" \
        | python3 -c "import sys,json
try:
    d=json.load(sys.stdin); print(d['choices'][0]['message']['content'].strip().replace(chr(10),' ')[:60])
except Exception: print('ERR')")
  low=$(echo "$ans" | tr 'A-Z' 'a-z')
  total=$((total+1))
  ok=0
  if [[ "$low" == *"$a1"* ]]; then ok=1; fi
  if [[ -n "$a2" && "$low" == *"$a2"* ]]; then ok=1; fi
  if [[ $ok -eq 1 ]]; then pass=$((pass+1)); fi
  detail="${detail}${id}=${ok}(${ans}) "
done

echo "ENGRAM_PROBE label=$LABEL pass=$pass/$total"
echo "  $detail"

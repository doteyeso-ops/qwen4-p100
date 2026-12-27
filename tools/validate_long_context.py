#!/usr/bin/env python3
"""Retrieve three unique facts buried in a ~65K-token archive through the live API."""
import argparse
import datetime
import json
import pathlib
import time
import urllib.request


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="http://127.0.0.1:8111")
    p.add_argument("--model", default="qwen4-35b-a3b-unc")
    p.add_argument("--target-approx", type=int, default=87300)
    p.add_argument("--timeout", type=float, default=360)
    p.add_argument("--out", default="long-context-validation.json")
    args = p.parse_args()
    filler = (
        "Operations log: routine inspection completed; pumps nominal; no unusual readings recorded. "
        "The archive continues with the next scheduled entry. "
    )
    repetitions = max(12, (args.target_approx * 4) // len(filler) + 1)
    records = {
        "A": "RECORD-A: The north vault tag is ALDER-314-RIVER.",
        "B": "RECORD-B: The central vault tag is COBALT-7429-ORCHID.",
        "C": "RECORD-C: The south vault tag is EMBER-58-FALCON.",
    }
    parts = []
    for i in range(repetitions):
        if i == repetitions // 4:
            parts.append(records["A"])
        elif i == repetitions // 2:
            parts.append(records["B"])
        elif i == (3 * repetitions) // 4:
            parts.append(records["C"])
        parts.append(f"{i + 1:05d}. {filler}")
    document = "\n".join(parts)
    messages = [
        {"role": "system", "content": "You are a precise archivist. Answer only from the supplied archive."},
        {"role": "user", "content": document + "\n\nQuestion: What are the exact north, central, and south vault tags recorded in the archive? List A, B, and C."},
    ]
    body = {
        "model": args.model, "messages": messages, "max_tokens": 96,
        "temperature": 0.0, "stream": False, "cache_prompt": False,
        "reasoning_effort": "none",
    }
    started_at = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    started = time.perf_counter()
    req = urllib.request.Request(args.base.rstrip("/") + "/v1/chat/completions",
                                 data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=args.timeout) as response:
        data = json.load(response)
    wall = time.perf_counter() - started
    answer = data["choices"][0]["message"].get("content", "")
    checks = {k: v.split(" is ")[1].rstrip(".") in answer for k, v in records.items()}
    result = {
        "started": started_at, "wall_s": round(wall, 2), "target_approx_tokens": args.target_approx,
        "timings": data.get("timings"), "usage": data.get("usage"),
        "answer": answer, "exact_tag_checks": checks, "all_tags_retrieved": all(checks.values()),
        "finish_reason": data["choices"][0].get("finish_reason"),
    }
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["all_tags_retrieved"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

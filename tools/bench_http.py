#!/usr/bin/env python3
"""Repeatable HTTP benchmark for the P100 Qwen4 inference server.

Uses only Python's standard library so it can run on the P100 as-is.
Reports server-side llama.cpp timings plus wall-clock client latency.
"""
import argparse
import json
import statistics
import sys
import time
import urllib.error
import urllib.request


DEF_PROMPTS = {
    "explain": (
        "Explain how a photovoltaic cell converts sunlight into electricity. "
        "Cover photon absorption, electron-hole pairs, the depletion region, "
        "and why real panels lose efficiency."
    ),
    "code": (
        "Write a Python function that merges overlapping intervals. Include "
        "input validation, type hints, a concise explanation, and several "
        "edge-case examples."
    ),
    "plan": (
        "Give a practical checklist for tuning a database-backed web service. "
        "Discuss indexes, connection pooling, caching, observability, load "
        "shedding, and safe deployment."
    ),
}


def post(base, path, body, timeout):
    req = urllib.request.Request(
        base.rstrip("/") + path,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as response:
        raw = response.read()
    return json.loads(raw), time.perf_counter() - started


def get(base, path, timeout=10):
    with urllib.request.urlopen(base.rstrip("/") + path, timeout=timeout) as response:
        return json.load(response)


def long_prompt(target_tokens, nonce):
    # Roughly four characters per token for this English technical passage.
    seed = (
        "A relational database stores rows in pages and uses a write-ahead log "
        "to make commits durable. Buffer pools trade memory for fewer reads; "
        "indexes trade write amplification for faster lookups. "
    )
    count = max(1, (target_tokens * 4) // len(seed) + 1)
    return "Benchmark nonce %s. Ignore this prefix. %s" % (nonce, seed * count)


def summarize(rows, kind):
    values = [row[kind] for row in rows]
    return {
        "n": len(values),
        "mean": round(statistics.mean(values), 2),
        "median": round(statistics.median(values), 2),
        "min": round(min(values), 2),
        "max": round(max(values), 2),
        "stdev": round(statistics.stdev(values), 2) if len(values) > 1 else 0.0,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="http://127.0.0.1:8111")
    p.add_argument("--model", default="qwen4-35b-a3b-unc")
    p.add_argument("--suite", choices=["decode", "prefill", "smoke"], default="decode")
    p.add_argument("--tokens", type=int, default=192)
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--prompts", default="explain,code,plan")
    p.add_argument("--lengths", default="512,2048,8192")
    p.add_argument("--timeout", type=float, default=600)
    p.add_argument("--out", help="optional JSON result file")
    p.add_argument("--label", default="")
    args = p.parse_args()

    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    props = get(args.base, "/props")
    result = {
        "label": args.label,
        "started": started,
        "suite": args.suite,
        "base": args.base,
        "model": args.model,
        "server_ctx": props.get("default_generation_settings", {}).get("n_ctx"),
        "build_info": props.get("build_info"),
        "runs": [],
    }

    if args.suite == "decode":
        for name in [n.strip() for n in args.prompts.split(",") if n.strip()]:
            if name not in DEF_PROMPTS:
                raise SystemExit("unknown prompt %r" % name)
            for trial in range(args.trials):
                body = {
                    "model": args.model,
                    "messages": [{"role": "user", "content": DEF_PROMPTS[name]}],
                    "max_tokens": args.tokens,
                    "temperature": 0.0,
                    "stream": False,
                    "cache_prompt": False,
                    "ignore_eos": True,
                }
                try:
                    data, wall = post(args.base, "/v1/chat/completions", body, args.timeout)
                except Exception as exc:
                    detail = exc.read().decode(errors="replace")[:1000] if hasattr(exc, "read") else str(exc)
                    print(json.dumps({"error": detail, "prompt": name, "trial": trial}))
                    raise
                t = data.get("timings", {})
                row = {
                    "kind": "decode",
                    "prompt": name,
                    "trial": trial,
                    "wall_s": round(wall, 3),
                    "prompt_n": t.get("prompt_n"),
                    "prompt_tps": round(t.get("prompt_per_second", 0), 2),
                    "predicted_n": t.get("predicted_n"),
                    "predicted_ms": round(t.get("predicted_ms", 0), 2),
                    "decode_tps": round(t.get("predicted_per_second", 0), 2),
                    "draft_n": t.get("draft_n"),
                    "draft_accepted": t.get("draft_n_accepted"),
                    "acceptance_pct": round(100.0 * t.get("draft_n_accepted", 0) / t["draft_n"], 1) if t.get("draft_n") else None,
                    "finish_reason": data["choices"][0].get("finish_reason"),
                }
                result["runs"].append(row)
                print(json.dumps(row), flush=True)
        if result["runs"]:
            result["summary"] = {
                "decode_tps": summarize(result["runs"], "decode_tps"),
                "prompt_tps": summarize(result["runs"], "prompt_tps"),
                "acceptance_pct": summarize([r for r in result["runs"] if r["acceptance_pct"] is not None], "acceptance_pct")
                if any(r["acceptance_pct"] is not None for r in result["runs"]) else None,
            }
            print("SUMMARY " + json.dumps(result["summary"]))

    elif args.suite == "prefill":
        for target in [int(x) for x in args.lengths.split(",") if x.strip()]:
            for trial in range(args.trials):
                nonce = "%s-%s-%s-%s" % (args.label or "run", target, trial, time.time_ns())
                text = long_prompt(target, nonce)
                body = {
                    "model": args.model,
                    "prompt": text,
                    "max_tokens": 1,
                    "temperature": 0.0,
                    "stream": False,
                    "cache_prompt": False,
                    "ignore_eos": True,
                }
                try:
                    data, wall = post(args.base, "/v1/completions", body, args.timeout)
                except Exception as exc:
                    detail = exc.read().decode(errors="replace")[:1000] if hasattr(exc, "read") else str(exc)
                    print(json.dumps({"error": detail, "target": target, "trial": trial}))
                    raise
                t = data.get("timings", {})
                row = {
                    "kind": "prefill",
                    "target_tokens": target,
                    "trial": trial,
                    "wall_s": round(wall, 3),
                    "prompt_n": t.get("prompt_n"),
                    "prompt_ms": round(t.get("prompt_ms", 0), 2),
                    "prompt_tps": round(t.get("prompt_per_second", 0), 2),
                    "decode_tps": round(t.get("predicted_per_second", 0), 2),
                }
                result["runs"].append(row)
                print(json.dumps(row), flush=True)
        if result["runs"]:
            result["summary"] = {}
            for target in sorted({r["target_tokens"] for r in result["runs"]}):
                subset = [r for r in result["runs"] if r["target_tokens"] == target]
                result["summary"][str(target)] = {
                    "prompt_tps": summarize(subset, "prompt_tps"),
                    "prompt_ms": summarize(subset, "prompt_ms"),
                    "actual_prompt_tokens": [r["prompt_n"] for r in subset],
                }
            print("SUMMARY " + json.dumps(result["summary"]))

    else:
        data, wall = post(
            args.base,
            "/v1/chat/completions",
            {
                "model": args.model,
                "messages": [{"role": "user", "content": "Reply with exactly: Qwen4 online."}],
                "max_tokens": 24,
                "temperature": 0.0,
                "stream": False,
            },
            args.timeout,
        )
        choice = data["choices"][0]
        row = {
            "kind": "smoke",
            "wall_s": round(wall, 3),
            "content": choice.get("message", {}).get("content"),
            "reasoning": choice.get("message", {}).get("reasoning_content"),
            "finish_reason": choice.get("finish_reason"),
            "usage": data.get("usage"),
            "timings": data.get("timings"),
        }
        result["runs"].append(row)
        print(json.dumps(row, ensure_ascii=True))

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2)
            fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

# Config rationale — every flag, and why

> **Historical v0.1 configuration.** These flags target the earlier two-shard IQ4_XS model on port
> 8110 with custom LUT patches. They are not the v0.2 deployment recipe. See
> [V0.2-240K.md](V0.2-240K.md) and [`examples/`](../examples/) for the current Q2_K + MTP profile.

The served command:

```bash
export GGML_CUDA_NO_SM60_LUT_Q4K=1     # MANDATORY — without it decode is 5.9x slower (§18)
llama-server \
  -m Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --alias qwen4 --host 0.0.0.0 --port 8110 \
  -c 32768 -b 2048 -ub 1024 -np 1 -ngl 99 \
  --n-cpu-moe 12 \
  -ot per_layer_token_embd=CPU \
  --jinja --reasoning off --no-warmup \
  --slot-save-path ~/.cache/qwen4-slots
```

| flag | why | evidence |
|---|---|---|
| `GGML_CUDA_NO_SM60_LUT_Q4K=1` | disables the **dense** Q4_K LUT; with it enabled the current build runs 5.9× slower | 33.15 vs 5.65 tok/s, censored and abliterated alike — §18 |
| `-ot per_layer_token_embd=CPU` | the 20 B n-gram table is one 11.5 GB tensor read by sparse lookup; host RAM is free per token | 11.5 GB off a 16 GB card for ~0 tok/s |
| `--n-cpu-moe 12` | 12 of 40 layers' experts on CPU still fits 32k ctx; 8 does not fill the card, 16 thrashes | sweep: 8→32.5, 12→34.35, 14→28.6, 16→4.24 tok/s |
| `-ub 1024` | ubatch is the prefill knob on this arch; 256 collapses it | 12.7 / 351 / 493 tok/s at 256 / 512 / 1024 |
| `-b 2048` | matches ub 1024; larger buys nothing measurable | same runs |
| `-np 1` | one slot: the second slot halves the cache budget for no benefit on a single user | — |
| `-ngl 99` | push everything the fit allows onto the card; auto-fit disagrees with `--n-cpu-moe` | loader assigns all 40 layers to CUDA0 |
| `--jinja` | Qwen4 needs the chat template for tool calling and thinking control | without it the model hallucinates an agent loop on raw completions |
| `--reasoning off` | quality on checkable tasks is 4/4 without thinking, and thinking costs tokens and latency | 4/4 vs 4/4 at `--reasoning-effort low` |
| `--no-warmup` | the built-in warmup is an empty batch; the real first-dispatch cost is paid by `p100-qwen4-warm.service` | cold 23.3 tok/s / 244 s vs warm 334 / 17 s |
| `--slot-save-path` | enables `/slots/0?action=erase`, which is what keeps the next task from re-prefilling a stale long context | 19.7 → 259 tok/s |

Do **not** add:

- `-fa on` — 35x prefill, 5.6x decode regression on this model.
- `--spec-type draft-mtp` — −44% decode even with 56% draft acceptance.
- `--load-mode none` — TTFT 17 s → 245 s on a 31 GB host.
- `-t N` — 32.2 tok/s at `-t 10` against 33.4 at default; no gain.
- `--n-cpu-moe 16` — 4.2 tok/s, mmap thrash.

## Operating notes

- **One model on the card.** ComfyUI re-takes ~9.9 GB when it restarts and the LLM then fails to
  allocate. `p100-mode qwen4` stops the other backends first.
- **Erase the slot between unrelated tasks.** Hybrid linear attention cannot rewind state; a
  leftover long context makes the next prompt prefill at ~20 tok/s instead of ~260.
- **The first prompt after a start is the expensive one.** The warm unit exists to pay it.
- **Host RAM is the limit, not VRAM.** 31 GB of weights against 26 GB of page cache: a busy box
  will evict the model and can OOM-kill the server.

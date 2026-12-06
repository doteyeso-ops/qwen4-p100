# qwen4-p100 — Qwen4-35B-A3B serving on a Tesla P100 (sm_60)

Measured bring-up of a 31 GB MoE model on a 2016 card: 16 GB HBM2, no tensor cores, no DP4A,
CUDA 12.0, driver 580.

**33 tok/s decode · 493 tok/s prefill (2k prompt) · 32k context · 15.5 GiB VRAM**

No cloud, no second GPU, no tensor-core math. Everything here was measured on one
Tesla P100-PCIE-16GB in a Dell T3600 (Xeon E5-1650, 31 GB DDR3-1600).

Companion write-up on HuggingFace (recipe, benchmarks, kernel, limits):
**https://huggingface.co/bRadfordd/qwen4-35b-a3b-p100**

Read in this order: `docs/FINDINGS.md` (the measured log, including what failed and what I had to
correct), `docs/CONFIG.md` (every flag with its evidence), `docs/SELF-REPORT.md` (I asked the model
what it needed; two of its claims were checkable and both were wrong).

## The model is bigger than the card, twice over

| shard | content | size |
|---|---|---|
| shard 1 | transformer + embeddings + output head | 20.5 GB |
| shard 2 | `per_layer_token_embd` — one 20 B-parameter n-gram table | 11.5 GB |

Two things make it fit:

1. **The n-gram table is sparse.** Lookups touch a handful of rows per token, so
   `-ot per_layer_token_embd=CPU` parks 11.5 GB in host RAM for almost no per-token cost.
2. **MoE experts are sparse too.** `--n-cpu-moe 12` keeps 12 of 40 layers' experts on the CPU;
   each token only routes to 8 of 256 experts per layer, so most of those weights are never read.

## Measured results

All numbers from `llama-bench` (`-b 2048 -ub 1024`) or the HTTP API's own timings, one card,
repeats ≥ 2. Reproduce with `scripts/bench.sh`.

| metric | value | notes |
|---|---|---|
| decode | **33.0–33.5 tok/s** (served), **34.35–34.50** (`tg64`) | 16k ctx, `--n-cpu-moe 12` |
| prefill | **492.6 tok/s** | 2k prompt, `-ub 1024` |
| prefill | 423 tok/s / 334 tok/s | 5.7k prompt (warm / repeat) |
| prefill | 62.3 tok/s | 23.9k prompt → 383 s TTFT |
| VRAM | 15.5 GiB | 32k ctx, slots 1 |
| clock / power | 1328/1328 MHz, 60 W of 250 W | not thermal, not power-limited |

### What moved the needle

| change | effect |
|---|---|
| `-ub 1024` (vs 256) | prefill 12.7 → **493** tok/s at 2k; decode flat |
| MoE LUT kernel (this repo) | **+1.6%** decode at 32k context with `GGML_CUDA_NO_SM60_LUT_Q4K_MOE` off (published as +11.6%; retracted — §16) |
| slot erase between unrelated tasks | 19.7 → **259** tok/s prefill on the next task |
| engram table on host RAM | fits 11.5 GB on a 16 GB card for ~0 per-token cost |

### What failed (matched controls, published as measured)

| idea | result |
|---|---|
| **flash attention on** | prefill 493 → **14.1** tok/s, decode 34.5 → **6.2** (35x / 5.6x slower) |
| **MTP speculative decoding** | 31.9 → **18.0** tok/s (56% draft acceptance) = **−44%** |
| n-gram / prompt-lookup speculation | not retried here; measured negative on this card before |
| `--load-mode none` | TTFT 17 s → **245 s** (31 GB model on 31 GB RAM) |
| `-t 10` vs default | 32.2 vs **33.4** tok/s — no gain, reverted |
| **dense Q4_K LUT** on the current build | decode 33.15 → **5.65** tok/s = **5.9× slower**, prefill 138.5 → 7.25. `GGML_CUDA_NO_SM60_LUT_Q4K=1` is **mandatory** — §18 |

## The kernel

`patches/0001-ggml-cuda-moe-lut-q4k-sm60.patch` adds an expert-aware (`MUL_MAT_ID`) variant of a
bit-plane LUT GEMV for Q4_K on compute capability 6.0, on top of a dense Q4_K/Q5_K/Q6_K LUT series.

Mechanism: on sm_60 `ggml_cuda_dp4a` expands to 4 BFE + 4 XMAD, so a K-quant matvec is
instruction-bound at ~182–197 GB/s against ~540 GB/s of measured HBM. Bit-transposing each group of
8 weights into one plane byte per quant bit replaces the nibble extract with a 256-entry
shared-memory lookup, `dot = Σ_b 2^b T[i_b]`, keeping the min/offset term. The repack is **in place**
(same bytes, permuted), so it costs no extra VRAM — which matters when the model already fills the card.

Verified: perplexity identical to four decimals (PPL 5.0777 both arms, `-b 1` to force the decode
path), byte-identical 328-char completion at temp 0, per-tensor `nbad=0` at ~1e-6 max abs error.

Caveats, stated plainly: the gain is workload-shaped (Q4_K experts only — IQ2_S gate/up tensors are
untouched), the fused gate/up and shared-expert paths fall back to stock, and at `--n-cpu-moe 12`
the staging buffer does not fit so the win shows up at `--n-cpu-moe 14` instead.

## Serving

```bash
# one model on the card at a time
scripts/serve.sh              # llama-server on :8110, 32k ctx
scripts/bench.sh              # the numbers above
scripts/q4-lean-harness "task"  # lean Hermes profile (~4k prompt) against the endpoint
```

`scripts/q4-lean-harness` exists because a skill-heavy agent prompt (~30.8k tokens) cannot fit a
local window. The lean profile measures **3,950 prompt tokens** and completes real tool loops
(measured: fix a failing test in 5 API calls / 7 tool calls; read hostname + free disk, both
verified against the machine).

## Reproduce

1. llama.cpp at the commit this patch applies to, `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=60`,
   **CUDA 12.x** (CUDA 13 cannot compile sm_60), driver ≤ 580.
2. Apply `patches/0001-*.patch`.
3. Qwen4 needs a tokenizer pre-type the November tree lacks — 4 lines mapping `qwen4` to the
   qwen35 pre-tokenizer with `ignore_merges`.
4. `scripts/serve.sh` with `-ot per_layer_token_embd=CPU --n-cpu-moe 12 -fa off-or-auto`.

## Limits

- 31 GB of weights against 26 GB of page cache: the model evicts itself, and this box was
  OOM-killed mid-benchmark once. 64 GB of RAM is the fix; no flag substitutes for it.
- Cold first prompt on a thrashed cache: 23 tok/s prefill / 244 s TTFT vs 334 / 17 s warm.
- Depth kills prefill: 423 → 62 tok/s between a 5.7k and a 23.9k prompt.
- This is a single-card result. Do not read it as a promise for two P100s or for a different quant.

## License / provenance

The patch here is ours. The engine work it builds on — `junkgpulab/llama.cpp-p100` (sm_60 kernels)
and `Kmic-68`'s patch series — is theirs; this is additive, not a fork of their optimisations.
Qwen4-35B-A3B weights are Apache-2.0 per the upstream model card.

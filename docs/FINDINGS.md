# Findings — Qwen4-35B-A3B on one Tesla P100

Everything below was measured on a single Tesla P100-PCIE-16GB (sm_60, CUDA 12.0, driver 580) in a
Dell T3600: Xeon E5-1650 (6c/12t), 31 GB DDR3-1600, SATA SSD. Model: `Qwen4-35B-A3B`, unsloth
`UD-IQ4_XS` (4.25 bpw, 29.83 GiB, 56.38 B params).

Where a number appears twice with different values, both runs are listed — repeatability on this
card is ±1–3%, and single-run numbers are not evidence.

## 0. Bench discipline (read this before trusting any number below)

**Run each arm twice and report the second.** The first run after a cold page cache measures
12.7 tok/s prefill and 4.5 tok/s decode at the *same* config that measures 342 and 34.4 warm — a 27x
prefill difference that looks exactly like a broken flag. It produced three false leads in this log:

| arm | first (cold) | warm |
|---|---|---|
| `-ub 256` | 12.7 pp / 6.2 tg | (the flag really is bad, but not by this much) |
| `-t 6` | — | 34.4 tg at default, so the 5.9 was cold cache, not threads |
| `-ot` control (after deleting 60 GB of model files) | 12.71 pp / 4.46 tg | **342.2 / 34.43**, then 341.2 / 34.32 |

Anything that touches a 31 GB model on a 31 GB host evicts the cache. Either warm it (`cat
model.gguf > /dev/null`, 20 GB fits) or discard the first run. One exception: the flash-attention
comparison in §5 is trustworthy because both arms were run back-to-back in the same warm session and
the difference is 35x — far outside this effect.


## 1. It does not fit, twice over

The GGUF is 31 GB: a 20.5 GB transformer shard and an 11.5 GB shard holding **one tensor**,
`per_layer_token_embd[128, 160003584]` at IQ4_NL (4.5 bpw) — 20 B parameters of n-gram (engram)
table.

Two sparsity assumptions make it fit:

- The n-gram table is read by lookup, a few rows per token. `-ot per_layer_token_embd=CPU` moves
  the whole 11.5 GB to host RAM for close to zero per-token cost.
- MoE routing touches 8 of 256 experts per layer. `--n-cpu-moe 12` keeps 12 of 40 layers' experts
  on the CPU and costs surprisingly little (see the sweep below).

## 2. Tokenizer before memory

The first load failure was not VRAM:

```
error loading model: error loading model vocabulary: unknown pre-tokenizer type: 'qwen4'
```

A four-line change in `src/llama-vocab.cpp` maps `qwen4` to the qwen35 pre-tokenizer with
`ignore_merges = true`, matching upstream. Worth checking before blaming the model for anything.

## 3. The fit sweep (`--n-cpu-moe`)

`llama-bench -p 512 -n 64 -r 3 -b 2048 -ub 1024`, 16k ctx.

| layers on CPU | decode (tg64) | prefill (pp512) |
|---|---|---|
| 8 | 32.5 | 263 |
| 10 | 31.9 | 243 |
| 12 | 34.35 / 33.4 | 341 |
| 14 | 28.6–31.9 | 221 |
| 16 | 4.24 | — (mmap thrash) |

The curve is flat from 8 to 14. That is the single most useful measurement here: it says the CPU
side is not the bottleneck, so a faster CPU would not buy much (see §7).

## 4. ubatch is a 39x trap

`llama-bench`, 2048-token prompt:

| `-ub` | prefill | decode |
|---|---|---|
| 256 | **12.7** tok/s | 6.2 |
| 512 | 351 | 34.2 |
| 1024 | **493** | 34.4 |

A 96-token benchmark looks healthy at 256. Long prompts collapse by ~39x. If a local model "feels
slow" on long inputs, measure prefill at 2k, not at 100.

## 5. Flash attention is a trap on this arch

Same flags, same context, one switch:

| | prefill (2k) | decode |
|---|---|---|
| `-fa off` | **492.6** tok/s | **34.50** tok/s |
| `-fa on` | 14.15 tok/s | 6.19 tok/s |

35x and 5.6x. The FA kernels exist for sm_60; they run terribly. `auto` resolves to off and is the
correct setting for this model. Explicit `-fa off` at 32k context fails context creation (the FA-off
path needs the larger KV allocation), so `auto` is what we ship.

Note: this is the same numeric fingerprint (≈14 tok/s prefill / ≈6 tok/s decode) as two other
"slow" arms in this log (`-ub 256`, `-t 6`). Those were also run under memory pressure, so the
fingerprint is a diagnostic to check, not a proven cause.

## 6. Speculation: MTP loses, with a matched control

`--spec-type draft-mtp -md mtp-Qwen4-35B-A3B-Q8_0.gguf --spec-draft-n-max 2 --spec-draft-p-min 0.2`
at `-ub 1024`, same context:

| arm | decode | draft acceptance |
|---|---|---|
| no MTP, `--n-cpu-moe 14` (control) | 31.9 tok/s | — |
| MTP n-max 2, `--n-cpu-moe 14` | **18.0** tok/s | 56% (100/178) |

−44%. A 3-token verify batch re-runs the Gated DeltaNet state update through the slow batch path, so
it costs more than three decodes. This is the third arch on this card where on-device speculation
lost; treat "free spec decode" as a hypothesis, not a habit.

## 7. Hardware: what is and is not the wall

- Card at 1328/1328 MHz, 35 °C, 60 W of a 250 W limit under load — no throttle, no power cap.
- `read_bytes` deltas from `/proc/<pid>/io` over a 192-token generation: **0**. Warm decode does no
  disk I/O.
- Consequence: decode is ALU/staging-bound on the GPU, not host-bound. A CPU upgrade would speed
  model loads, not tokens. The RAM upgrade matters for a different reason (§8).

## 8. Host RAM is the current wall

31 GB of weights, 26 GB of page cache, 31 GB of RAM. The model cannot be resident, so it evicts
itself:

| state | prefill (5.7k prompt) | TTFT |
|---|---|---|
| cold / thrashed | **23.3** tok/s | **244 s** |
| warm | **334.5** tok/s | **17 s** |

And under load it dies: `llama-server` was SIGKILLed mid-benchmark (OOM). A warm-up unit
(`p100-qwen4-warm.service`) pays the one-time first-dispatch cost so the user's first prompt is not
the one that pays it — measured 333.7 tok/s / 17.0 s on the first request after a clean start, with
the caveat that the page cache was also warm from prior runs.

## 9. The kernel

`patches/0001-ggml-cuda-moe-lut-q4k-sm60.patch`: an expert-aware (`MUL_MAT_ID`) variant of a
bit-plane LUT GEMV for Q4_K on cc 6.0.

Why it exists: on sm_60 `ggml_cuda_dp4a` becomes 4 BFE + 4 XMAD, so K-quant matvecs are
instruction-bound at ~182–197 GB/s against ~540 GB/s measured peak. Transposing each group of 8
weights into one plane byte per quant bit replaces the nibble extract with a 256-entry shared-memory
lookup (`dot = Σ_b 2^b T[i_b]`), preserving the min/offset term.

End-to-end, `--n-cpu-moe 14`, `-ub 1024`, 3 runs each:

| arm | decode |
|---|---|
| LUT MoE off | 29.51 ± 0.35 |
| LUT MoE on | **32.94 ± 0.01** |

+11.6%. Verification:

- Perplexity **5.0777** in both arms, identical to four decimals, with `-b 1` to force the decode
  path (batched prefill would not dispatch the kernel at all).
- A 328-char temp-0 completion hashes the same in both arms.
- Per-tensor self-check: `nbad=0`, max abs error ~1e-6 (fp32 accumulation order, not bit-exact).

Coverage, stated honestly: Q4_K only. In this quant that is the 40 `ffn_down_exps` tensors (6.0 GB
of 31 GB); the gate/up experts are IQ2_S and are untouched, and fused gate/up or shared-expert
dispatches fall back to stock. At `--n-cpu-moe 12` the staging buffer does not fit, so the win shows
at 14 — which is why the served config and the kernel result do not line up yet.

## 10. Harness: the prompt, not the model

Hermes' default profile sends ~30.8k tokens. A lean profile (`--toolsets file,terminal`, no skills)
measures **3,950** prompt tokens and completes real work:

- fix a failing test: 5 API calls, 7 tool calls, correct minimal patch, test re-verified outside the
  agent (3,101 input / 456 output tokens)
- read hostname + free disk space: correct values, verified against the machine, including recovering
  from a missing `wmic` by switching to PowerShell

Quality on chat-template requests was 4/4 (bat-and-ball $0.05, an off-by-one fix, strict JSON
extraction, tool-call JSON) at `--reasoning off`, and 4/4 again with `--reasoning-effort low` — so
thinking is not paying for itself on this class of task.

Two operational lessons:

- **Erase the slot between unrelated tasks.** Hybrid linear attention cannot rewind state, so a
  leftover 23.9k context makes the next prompt prefill at 19.7 tok/s instead of 259.
- A raw `/completion` request without the chat template makes this model hallucinate an agent loop
  (`Found 5 files src/agent.py`) — that is a test-design error, not a model defect. Use the chat
  endpoint.

## Open items

1. 64 GB of RAM → whole model resident; ends the OOM/eviction class. **This is the cheapest fix
   available and the one I would buy before doing more software work.**
2. The engram requant does not work — see §11. It needs a different target type than the obvious one.
3. Make the MoE LUT engage at `--n-cpu-moe 12` (staging VRAM), and extend it to IQ2_S experts.
4. 24k-prompt TTFT (383 s) is depth-bound prefill; a smaller working window plus compression is the
   correct answer, not a bigger one.

## 11. The engram requant: measured, and why it fails

Aim: `per_layer_token_embd` is 11.8 GB of the 32 GB file. Cutting it would let the whole model fit a
31 GB host's page cache, which is the actual failure mode here (§8).

Attempt: `llama-gguf-split --merge` both shards (llama-quantize only loads the shard it is handed, so
`--tensor-type` never reaches this tensor otherwise), then

```
llama-quantize --allow-requantize --tensor-type per_layer_token_embd=iq2_s merged.gguf out.gguf copy
```

Result: **the output grew, it did not shrink.** At 29.75 GB it was still writing; the source is
32.04 GB with an 11.8 GB table, so no space was being saved.

The mechanism is block geometry, and it is worth knowing before anyone repeats this:

- The tensor is `[128, 160003584]` — **rows of 128 weights**.
- Unsloth stores it as **IQ4_NL**, a *32-weight* block type: 4 blocks per row, 18 B each = 72 B/row
  → 11.5 GB. That is a deliberate choice, not an accident.
- IQ2_S/Q3_K/Q4_K and every other K/IQ2-and-up type are **256-weight super-blocks**. A 128-wide row
  gets padded to a full 256-block: 82 B/row for IQ2_S → **13.1 GB**, i.e. *larger than the original*
  at a lower bit rate.

So "requantize the big table to a smaller format" is backwards for this shape unless the target uses
a block that divides 128. The candidates:

| target | block | bytes/row | table size | verdict |
|---|---|---|---|---|
| IQ4_NL (current) | 32 | 72 | 11.5 GB | what ships |
| IQ2_S | 256 (pads) | 82 | 13.1 GB | **measured worse** |
| Q2_0 | 64 | 36 | ~5.8 GB (arithmetic) | the only worth trying |

Q2_0 is untested here — it would need another 45-minute quantize plus a perplexity gate, and even if
it lands the model goes 32 → ~26 GB against 26 GB of page cache, which is still marginal. Given
that 64 GB of RAM removes the whole problem class for the price of four DIMMs, the requant is not the
better buy. Recorded so it is not re-attempted blind.

Both shards are untouched and the served model is unchanged; the merge and the partial requant were
deleted.


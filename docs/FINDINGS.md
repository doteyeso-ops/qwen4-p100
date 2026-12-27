# Findings — Qwen4-35B-A3B on one Tesla P100

> **Historical v0.1 log.** Measurements below used the earlier `UD-IQ4_XS` model and custom LUT
> build. They remain useful as negative results and kernel evidence, but the current serving
> default is the Q2_K + q8_0-KV 240K profile in [V0.2-240K.md](V0.2-240K.md).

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

## 11. The engram requant: IQ2_S is refused outright, Q2_0 is the one viable target

Aim: `per_layer_token_embd` is 11.8 GB of the 32 GB file. Cutting it would let the whole model fit a
31 GB host's page cache, which is the actual failure mode here (§8).

Attempt: `llama-gguf-split --merge` both shards (llama-quantize only loads the shard it is handed, so
`--tensor-type` never reaches this tensor otherwise), then

```
llama-quantize --allow-requantize --tensor-type per_layer_token_embd=iq2_s merged.gguf out.gguf copy
```

Result: **nothing was quantized at all.** I killed the run at 29.75 GB while it was still copying; it
was on a 32.04 GB trajectory — a byte-for-byte copy of its own input.

The reason is the trailing `copy` argument. In `tools/quantize/quantize.cpp` the `copy` ftype sets
`params.only_copy = true`, and `tensor_allows_quantization()` then opens with:

```c
if (params->only_copy) return false;   // src/llama-quant.cpp:304
```

Every tensor is declined, so `--tensor-type` is parsed, matched, and never applied. `copy` is for
re-splitting and metadata edits; it is not a "keep everything else, change one tensor" mode.

**Retracted, twice.** The first version of this section claimed IQ2_S *pads* a 128-wide row to 13.1 GB.
That is false: `ggml_row_size()` asserts `ne % blck_size == 0` and computes an exact size — it cannot
pad. The second version blamed `tensor_type_fallback()` demoting IQ2_S to IQ4_NL. That path does
exist and would fire, but it was never reached, because nothing was being quantized in the first
place. Both claims came from reading outcomes instead of the code; the code says `only_copy`.

What is actually true about the shape, and it still constrains us:

| target | block | divides 128? | bytes/row | table size |
|---|---|---|---|---|
| IQ4_NL (current) | 32 | yes | 72 | 11.5 GB |
| IQ2_S | 256 | **no** | — | incompatible; would fall back |
| Q2_0 | 64 | **yes** | 36 | **~5.76 GB** |

Q2_0 is the only sub-4.5-bit type whose 64-weight block divides 128, so it converts exactly: 18 B per
64 weights → 36 B/row → ~5.76 GB, saving **~5.7 GB** and taking the model to about 26.3 GB.
`ggml/src/ggml-cuda/getrows.cu:323` handles `GGML_TYPE_Q2_0`, so the lookup path exists on both CPU
and GPU — which is the failure mode that would otherwise make this pointless.

The correct invocation cannot use `copy`. It needs a real ftype with the per-tensor override on top
(`--tensor-type per_layer_token_embd=q2_0 IQ4_XS`), which means the transformer tensors are also
re-evaluated at IQ4_XS. Tensors already at IQ4_XS are byte-copied (the writer skips when
`cur_type == new_type`), so most of the file is untouched; anything the UD recipe had promoted
differently is re-quantized, and that is part of what the perplexity gate measures.

Both shards remain untouched and the served model is unchanged.

## 12. Q2_0 on the table: measured, and what it actually costs

The Q2_0 conversion works and does exactly what the arithmetic said:

| | baseline UD-IQ4_XS | flat requant + q2_0 |
|---|---|---|
| file | 32.04 GB (4.25 bpw) | **25.42 GB (3.61 bpw)** |
| table | 10,986.57 MiB IQ4_NL | **5,493.29 MiB q2_0** |
| PPL (`-c 512 -b 1 --chunks 3`) | 5.0777 | 5.4350 (+7%, but see the caveat) |
| 4-task suite | 4/4 | **3/4** |
| `tool_call` probe, temp 0, ×2 | emits the JSON | **refuses**: "I'm not able to execute tool calls…" |
| rare-fact probe (15 items) | 12/15 | 12/15 (not worse) |
| decode, warm | 33.0–34.5 tok/s | 32.0 tok/s |
| 5.7k prefill, warm | 422 tok/s, TTFT 17 s | 422 tok/s, **TTFT 13.4 s** |
| 5.7k prefill, cold cache | 23 tok/s, 246 s | 7.5–38 tok/s, 238 s (first run) |

Two things had to be checked before calling that a verdict:

- **PPL with 3 chunks has a chunk-sigma of ±0.51**, so a +0.36 gap is about one sigma. It is not
  evidence of anything on its own. The deterministic tool-call flip is the real signal.
- **UD-IQ4_XS is not a uniform IQ4_XS.** The recipe keeps attention and SSM weights at q8_0, the PLE
  projections (`blk.*.ple_key`, `ple_value`) at bf16, `token_embd` at q5_K and `output` at q6_K. Handing
  `llama-quantize` a plain ftype flattens all of that — 832 tensors get rewritten, not one. So the
  flat run measured *flattening + table*, and the tool-call loss most likely belongs to the attention
  and SSM weights going q8_0 → iq4_xs, not to the 20 B table going 4.5 → 2.25 bpw.

The honest summary of this arm: a 6.6 GB saving that fits the host's page cache and removes the
cold-prompt penalty, paid for with a capability the model is used for here. Not shippable.

### The same change, done properly

Preserving every original per-tensor type and moving *only* the table — 832 explicit
`--tensor-type name=<original type>` overrides, generated from the quantizer's own tensor dump:

| | baseline UD-IQ4_XS | flat + q2_0 | **types preserved + q2_0** |
|---|---|---|---|
| size | 32.04 GB | 25.42 GB | **26.28 GB (3.73 bpw)** |
| PPL | 5.0777 | 5.4350 (+7%) | **5.1517 (+1.5%, 0.16 sigma)** |
| 4-task suite | 4/4 | 3/4 | **4/4** |
| `tool_call`, temp 0 | JSON | refuses | **JSON** |
| rare-fact probe | 12/15 | 12/15 | **14/15** |
| decode, warm | 33.0–34.5 | 32.0 | 32.1 tok/s |
| 5.7k TTFT, cold cache | 246.9 s | 189.9 s | **173.8 s** |

So the table at 2.25 bpw costs ~1.5% perplexity — inside the chunk-sigma — and *zero* measurable
capability: every task passes, tool calling is intact, and the rare-fact probe is not worse (the one
remaining miss is a deliberately ill-posed item). The 6.6 GB saving and the 30% shorter cold TTFT are
real. The flat run's tool-call collapse belongs entirely to attention and SSM weights going q8_0 →
iq4_xs.

**The transferable lesson: on a UD/dynamic GGUF, never pass a bare ftype and assume "one tensor
changed".** `UD-IQ4_XS` keeps attention and SSM at q8_0, the PLE projections at bf16, `token_embd` at
q5_K and `output` at q6_K; a plain ftype rewrites all of them. Diff the tensor types first
(`--dry-run` prints them), and pin everything you are not deliberately changing.

## 13. Serving the small model: what actually holds up

Three config questions settled by measurement, and one number I had to retract.

**`--n-cpu-moe` is now VRAM-bound, not speed-bound.** On the 26.28 GB model at 32k context:

| `--n-cpu-moe` | VRAM | headroom | `tg64` |
|---|---|---|---|
| 10 | 16,213 MiB | **171 MiB** | 32.7–36.2 |
| 11 | 15,955 MiB | 429 MiB | — |
| 12 | 15,539–15,615 MiB | **769–845 MiB** | 34.3–34.6 |

The 36.15 tok/s I first measured at `ncmoe 10` **does not survive repetition**: the same config on the
same binary produced 32.69 two runs later. A 10% spread on an unchanged config is cache state, not
speed. And `ncmoe 10` leaves 171 MiB of VRAM, which is not a config to ship for a 5% mirage. The
service runs `ncmoe 12`: 34.5 tok/s, 769 MiB free.

**The MoE LUT does not engage here and it does not matter.** Paired A/B at `ncmoe 12`, alternating:

| | run 1 | run 2 | mean |
|---|---|---|---|
| `GGML_CUDA_NO_SM60_LUT_Q4K=1` (off) | 34.27 | 34.48 | 34.38 |
| LUT enabled | 34.59 | 34.53 | **34.56** |

+0.5%, inside run-to-run noise. The +11.6% from §9 needs `ncmoe 14`'s staging VRAM. The unit keeps
`GGML_CUDA_NO_SM60_LUT_Q4K=1` because the kernel bought nothing at the shipping config on the binary
this was measured on.

**That result no longer holds on the current build.** Re-measured after the rebuild, the same switch
is worth 5.9× in the other direction — see §18. The env var is now mandatory, not an optimisation
choice.

**The RAM claim, tested by removing the variable.** The 5.7k-prompt prefill on this box swings
21 → 71 → 345 → 450 tok/s depending on what else has read the disk. That is not the model, it is
26 GB of weights competing with a second copy for a 29 GB cache. Move the baseline shards out of the
directory, leaving the small model as the only file a reader can touch, and:

| | baseline 32.04 GB | small 26.28 GB |
|---|---|---|
| 5.7k prefill, isolated | 423 tok/s (warm), 23 tok/s (cold) | **449.9 / 449.9** |
| 5.7k TTFT, isolated | 17 s warm, 246.9 s cold | **12.6 s / 12.6 s** |

Identical to 0.1% across two runs is what cache-resident looks like; the oscillating numbers are what
thrashing looks like. 26.28 GB fits 31 GB with room, 32.04 GB does not — and once it fits, the
spread disappears rather than improving on average.

Service: `qwen4-ple-q2_0.gguf`, `-c 32768`, `--n-cpu-moe 12`, PLE on CPU, LUT keyword off, 15,615 MiB,
health 200. The baseline unit is backed up at `/etc/systemd/system/p100-qwen4.service.bak-baseline`.

## 14. Why it plateaus at ~34 tok/s, and the one lever left

Three config axes measured on the small model, all flat:

| axis | values tested | decode |
|---|---|---|
| `--n-cpu-moe` | 10, 11, 12, 14 | 33.3–35.0 (noise) |
| KV cache | `f16`, `q8_0` | 33.3–35.0 (noise) |
| MoE LUT | on, off (paired, alternating) | 34.38 vs 34.56 mean |

**Flatness across the CPU/GPU split is the finding.** Moving four layers of experts between DDR3 and
the card changes nothing, and quantizing the KV cache buys 366 MiB (15,539 → 15,173 MiB) without a
token of speed. Placement is not the bottleneck, and neither is KV traffic.

**Speculation is structurally dead here, with a number.** MTP measured 31.9 → 18.0 tok/s (−44%) at
56% acceptance, because the verify batch re-runs the Gated DeltaNet state update through the slow
batch path. A separate draft model, prompt-lookup, or n-gram speculation all pay that same verify
cost on this architecture — the draft is cheap, the verify is not. Do not spend another hour there
without first showing the verify batch got cheaper.

**The lever that is left is kernel coverage.** The sm_60 MoE LUT engages only when:

```c
ids != nullptr && src0->type == GGML_TYPE_Q4_K && src0->ne[0] % QK_K == 0
  && src0->ne[1] >= 1024 && ggml_is_contiguous(src0) && ... cc == PASCAL
```

The expert tensors in this model, by count over 41 layers:

| tensor | shape | type | LUT? |
|---|---|---|---|
| `ffn_down_exps` | [512, 2048, 256] | **Q4_K** | **yes** — ne[1]=2048, type matches |
| `ffn_gate_exps` | [2048, 512, 256] | **IQ4_XS** | no — wrong type *and* ne[1]=512 < 1024 |
| `ffn_up_exps` | [2048, 512, 256] | **IQ4_XS** | no — same two reasons |

So the kernel covers **one of the three expert tensors** — the one unsloth happened to leave at Q4_K.
Two thirds of the expert bytes, 80 layers' worth, still go through the stock IQ4_XS path. Extending
the LUT to IQ4_XS at the `[2048, 512]` shape is the remaining work with a measured precedent (the
+11.6% at ncmoe 14 came from covering no more than this third).

**What 64 GB of RAM does and does not buy.** It makes the 26.28 GB model resident with `--mlock`
instead of dependent on page-cache luck, so the 12.6 s TTFT stops being conditional and `--load-mode
none` stops being a disaster. It does **not** raise tok/s: the layer sweep is flat across CPU/GPU
placement, so moving more weights into host RAM cannot help decode.

## 15. ChunkSpec: checked, not applicable

`chunkspec-asset` was an API-side cost experiment — 249 frozen held-out requests, $0.0239 total — and
it falsified its own thesis (19.7% *more* expensive per completed workflow than native tool calls on
the strong model; a win only on the weak model, 7/8 vs 6/8). It never touched a decode loop, a
kernel, or a quantizer, so there is nothing in it to transfer to this problem.

What does transfer is its method: a same-session null control, because their cross-session drift was
21.7% — larger than any effect they were chasing. That is exactly the discipline that caught the
36.2 tok/s mirage in §13. Keep the null control, drop the asset.

## 16. Extending the LUT to all three expert tensors — and why it still doesn't help at 32k

The gate was `src0->type == Q4_K && src0->ne[1] >= 1024`. `ffn_gate_exps` and `ffn_up_exps` are
`[2048, 512, 256]`, so they failed on the shape alone — `ffn_down_exps` is `[512, 2048, 256]`. Their
type was also IQ4_XS, so two things had to change, and they were separated deliberately:

1. **Re-quantize the 80 gate/up tensors to Q4_K** (pinned, everything else untouched):
   `qwen4-ple-q2_0-lut.gguf`, 26.56 GB, 3.81 bpw (+0.56 GB), **PPL 5.1504** vs the shipped
   5.1517 — quality unchanged.
2. **Lower the gate to `ne[1] >= 256`** (commit `f55e0a9`).

Correctness was checked with the kernel's own reference path, which runs the stock kernel beside the
LUT and diffs the outputs — the check the earlier synthetic harness failed to be:

```
[lut-check q4k-moe] blk.12.ffn_gate_exps.weight  ch=8 n=4096  maxabs=4.77e-07  nbad=0  nbad5=0
[lut-check q4k-moe] blk.12.ffn_up_exps.weight    ch=8 n=4096  maxabs=4.77e-07  nbad=0  nbad5=0
```

That is fp32 round-off. The extension is exact, and it is the first real numerics verification of
this kernel on the gate/up shapes (the previous "bit-exact" claim came from a harness that asserted on
its own context setup and never ran).

**At small context it pays.** Paired, one load per arm, warm-up first, the on-arm running *first* so
it paid the cold cache: LUT on 34.0 tok/s steady vs off 31.4–33.2. **~+2.4%**, in the conservative
direction.

**At production context it runs, and it is worth about 2%.** Two corrections happened here.

First: I reported zero repacks at `-c 32768` and concluded the LUT was dead at production context.
That was wrong — the repack messages are gated behind `GGML_CUDA_SM60_LUT_VERBOSE=1`, and with it on
the same config reports **repacked=195**. Silence was a logging gap, not a code path.

Second: with the arms actually separated at 32k, the effect is small and consistent rather than large:

| arm (v3, `-c 32768`, ncmoe 12) | steady samples | median |
|---|---|---|
| LUT on | 33.81 / 34.22 / 34.04 | 34.04 |
| LUT off (`GGML_CUDA_NO_SM60_LUT_Q4K_MOE=1`) | 33.22 / 33.49 / 33.60 | 33.49 |
| KV `q8_0`, LUT on | 33.61 / 33.72 / 33.42 | 33.61 |
| KV `f16`, LUT on | 33.81 / 34.22 / 34.04 | 34.04 |

So: **+1.6% at production context, +2.4% at 8k** — one direction, same sign, both inside or at the
edge of this box's ±2% sampling spread. The honest number for the whole kernel is **~2%**, not the
+11.6% claimed in §9. That earlier figure came from a cross-session comparison, and this box's
session-to-session drift is larger than the effect (the same lesson ChunkSpec paid $0.02 to learn).

Every sample in every arm also starts at 6–18 tok/s and climbs to 34. That ramp is the disk, below.

**The 398 MB staging allocation is still real**, and still the thing to fix: it is requested at first
dispatch, after the KV cache has taken the card, and at ncmoe 12 that leaves 397 MiB. It succeeds
today only because the largest single expert tensor happens to fit; a larger context or a bigger
model would lose the LUT entirely. Repacking before KV allocation removes the dependency.

## 17. The actual bottleneck on this box is the disk

While waiting on a 26 GB load, the volume under `/mnt/p100-data` measured:

```
sda: 24 r/s, 4.1 MB/s read, r_await 700 ms, rareq-sz 167 KB, %util 31
sdb: 25 r/s, 8.2 MB/s read, r_await 34 ms
```

700 ms average read latency at 167 KB per request. SMART is clean — 0 reallocated, 0 pending,
37 °C, 6,859 h — so it is not dying, it is just slow, and mmap turns that into a page-fault storm.

Consequences, all measured here: a 26.5 GB load takes ~5 minutes; `llama-bench -p 0 -n 2` reports
**0.22 tok/s** because decode is faulting weights in; the first sample of every benchmark arm runs at
5–18 tok/s before settling at 34. That is also the mechanism behind the 246.9 s cold TTFT in §13.

Faster storage would change the felt experience more than any remaining kernel work, and it is
cheap: the model only has to be *read* once per session.

### What the disks actually are

```
sda  298.1G  WDC WD3200BPVT-22JJ5T0   (2.5" 5400rpm, model volume)
sdb  931.5G  WDC WD10EZEX-60M2NA00    (3.5" 7200rpm, root, 33G free)
```

Both rotational; there is no SSD or NVMe in the machine. Sequential direct reads:

| device | sequential (1 GiB, `iflag=direct`) | under mmap page faults |
|---|---|---|
| sda | **86.6 MB/s** | **4 MB/s, r_await 700 ms** |
| sdb | **194 MB/s** | — |

That ratio is the whole story: the drive is fine in a straight line and dies under 4K random
faults, which is exactly what mmap does to a 26 GB file.

Direct test of the obvious fix — `--load-mode none`, which reads the file sequentially and keeps it
resident instead of faulting it in:

| mode | ready | decode samples | TTFT |
|---|---|---|---|
| mmap (default) | 9 s (health returns before weights are touched) | 5.5, 33.3, 33.4, 33.2, 33.4 | 1.2 s |
| `--load-mode none` | 87 s | 6.3, 33.7, 33.7, 33.7, 33.7 | 1.2 s |

+1% steady and no fault-driven ramp, for 87 s of startup. At 31 GB that is a wash; the moment the
machine has 64 GB it becomes the correct default, because it removes the dependency on page-cache
luck entirely. Note this *reverses* §8's finding — `--load-mode none` was catastrophic on the 32 GB
original because it cannot fit in 31 GB. At 26.28 GB it fits.

## 18. The dense Q4_K LUT is 5.9× SLOWER on the current build — the kill switch is mandatory

Found while chasing an unrelated slowdown (a freshly-served abliterated model ran at ~15 tok/s when
it should do 34). The card benchmarks at 100% of its recorded FLOPS, the CPU is healthy, the RAM is
quad-channel and ECC-clean, and both disks are idle during decode — so the loss was software.

Paired A/B, `llama-bench -p 128 -n 64`, `--n-cpu-moe 12`, `-ot per_layer_token_embd=CPU`, one
variable: the presence of `GGML_CUDA_NO_SM60_LUT_Q4K` in the environment.

**Censored model (`qwen4-ple-q2_0.gguf`, 26.28 GB):**

| dense LUT | pp128 | tg64 |
|---|---|---|
| **on** (no env var) | 7.25 | **5.65** |
| **off** (`=1`) | 138.51 | **33.15** |

**5.9× decode, 19× prefill.**

**Abliterated model (`abl-26g.gguf`, same recipe):**

| dense LUT | pp128 | tg64 |
|---|---|---|
| **on** | 11.13 | **6.41** |
| **off** | 147.82 | **34.52** |

**5.4× decode, 13× prefill.** Two different weight sets, same penalty, so this is the kernel and not
the model.

Note `34.52` against the 34.50 baseline recorded in §13 — the baseline reproduces exactly once the
kernel is off. That is the cleanest confirmation available that the switch is the whole difference.

### Why this went unnoticed for so long

Two things, both my fault:

1. **Two different switches, one letter apart.** `mmvq.cu:1737` gates the dense `MUL_MAT` path on
   `GGML_CUDA_NO_SM60_LUT_Q4K`; `mmvq.cu:1474` gates the MoE `MUL_MAT_ID` path on
   `GGML_CUDA_NO_SM60_LUT_Q4K_MOE`. The repo's own A/B scripts (`scripts/lut-ab.sh`,
   `scripts/bench.sh`) test the **_MOE** variable. §16's +1.6% is a MoE measurement and is not
   contradicted by any of this. The dense kernel was never A/B'd after the rebuild.
2. **The service files already disable it.** Both units carry
   `Environment=GGML_CUDA_NO_SM60_LUT_Q4K=1`, so the daily driver was accidentally correct and the
   regression was invisible from the serving side. Verified in the live process environment
   (`/proc/<pid>/environ`), not just in the unit file.

### When it changed

§14 measured this exact variable as neutral: 34.38 off vs 34.56 on (+0.5%). Both measurements are
correct — they ran on different binaries. The only kernel commit in between is `f55e0a9`, which
widened the sm_60 LUT gate from `ne[1] >= 1024` to `ne[1] >= 256`. On the pre-extension binary the
dense kernel was neutral; on the current one it is 5.9× worse, consistent with it now firing on
shapes where the LUT is slower than the plain path.

**That attribution is likely, not proven.** Proving it needs a rebuild with the gate reverted to
`>= 1024` and the same paired A/B. Until then the safe reading is: the gate extension is the only
candidate, and the cost is real regardless of cause.

### What this means for anyone using this repo

The kill switch is not optional. Serving without it gets ~6 tok/s instead of ~34:

```bash
export GGML_CUDA_NO_SM60_LUT_Q4K=1
```

Faster than a rebuild, and it leaves the MoE LUT (the one §16 measured) free to be tested separately.

Open question, and the highest-value one left: **is the extended gate worth fixing rather than
avoiding?** The kernel was built to exploit sm_60's lack of DP4A. If it can be made selective —
engage only where it beats the fallback — the +1.6% might come back without the 5.9×. Right now the
honest summary is that the extension made the dense path much worse and nobody noticed, which is
exactly the failure mode this document exists to catch.

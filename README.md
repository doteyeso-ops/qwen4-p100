# qwen4-p100 — Qwen4-35B-A3B on one Tesla P100 (sm_60)

Measured serving and agent-integration notes for a 2016 Tesla P100-PCIE-16GB:
no tensor cores, no second GPU, one 16 GiB card, 62 GiB of host RAM.

**Current v0.2.2 production: Qwen4-35B-A3B UD-Q4_K_XL · 245,760-token context · ~22–24 tok/s decode · high-effort coding agent verified.**

> **v0.2.2 upgrade — higher-precision Qwen4 for actual task completion.**
> Removing the control vector was necessary but not sufficient. The original
> `ggml-org` Q2_K could solve short fresh repairs, yet on a longer real task at
> ~122K context it still degenerated into repeated “let me reconsider / let me
> write it” prose without calling a tool. Production now serves the **current
> Qwen4 model in Unsloth UD-Q4_K_XL**, 33.75 GiB over two SHA-256-verified
> shards, at the full 240K window with 32 of 40 MoE layers on host RAM. It
> measured **14,143 MiB VRAM used / 2,127 MiB free**, ~22–24 tok/s decode and
> ~150 tok/s prefill. It passed raw high-effort reasoning and an OMP end-to-end
> edit→test→self-correct→retest cycle. See
> [the v0.2.2 report](docs/V0.2.2-Q4-XL.md). The Q2_K numbers below are the
> historical v0.2 speed/capacity record, not the current throughput.

> **v0.2.1 correction — control vector removed; high reasoning restored.**
> Later controlled testing found that the `-0.15` refusal-control vector used
> during the v0.2 speed runs degraded coding-agent reasoning. With it, Qwen4
> looped in planning prose or failed to self-correct. The same Q2_K weights
> without the vector finished a real four-test repair through OMP, including a
> failed first test and a corrective tool call. Production now uses plain
> Q2_K, official thinking-mode sampling, and OMP `high` effort. See
> [the reasoning-fix report](docs/V0.2.1-REASONING-FIX.md). v0.2 speed and
> capacity measurements remain the record of that tested profile; the
> corrected profile was validated for reasoning and tool use, not re-benchmarked.

This is a field report plus reproducible configuration, not a new model checkpoint.
It records what ran, what it cost, what failed, and where the measurements stop.

## What changed in v0.2

v0.1 studied a different local variant: `UD-IQ4_XS` in two shards, served on port
8110 with custom dense/MoE LUT patches. That work is preserved as
[the v0.1 archive](docs/V0.1-README.md); its kernel findings remain part of
this repository.

v0.2 follows the later local `Qwen4-35B-A3B-Q2_K` imatrix GGUF (three shards,
25.95 GiB including the sparse embedding table) with the Q4_0 MTP draft and an
upstream-based `llama.cpp` build. **The v0.1 LUT patches are not used in this
profile.** The new result is not a faster kernel: it trades decode throughput
for a much larger usable context and enough output budget for an actual coding
agent.

| | v0.2 historical benchmark profile |
|---|---|
| GPU | 1× Tesla P100-PCIE-16GB, `sm_60`, 16,384 MiB |
| Host | Dell Precision T3600, Xeon E5-1650 6c/12t, 62 GiB usable RAM |
| Driver / runtime | NVIDIA 580.178.04, CUDA toolkit 12.0 |
| Server | `/home/user/llama-q4-base/build-q4/bin/llama-server`, build `b200-0f8f3d7b`, checkout `0f8f3d7b93ffb4db5b0ab5b159fe94b13d6593c9` |
| Main model | `Qwen4-35B-A3B-Q2_K` GGUF, 25.95 GiB total, `qwen4exp`, 40 layers, 256 experts / 8 active |
| Draft | `mtp-Qwen4-35B-A3B-Q4_0.gguf`, 1.01 GiB, one-token MTP speculation |
| Context | **245,760 tokens (240K)** |
| Main KV cache | **q8_0 K and V, resident on GPU** |
| Expert placement | **19 of 40 MoE layers in host RAM**, remaining 21 layers on GPU |
| Runtime vector | **None** in corrected production. The earlier `-0.15` vector, layers 10–30, was removed after it degraded reasoning |
| API | `http://<p100-host>:8111/v1`, model alias `qwen4-35b-a3b-unc` |
| Measured VRAM | **15,892 MiB used / 378 MiB free** after warm-up and long-context use |
| Measured host RAM | over 47 GiB still available while serving |

The current production server command is in
[`examples/qwen4-240k.service.example`](examples/qwen4-240k.service.example).
The original v0.2 speed runs used Q2_K and loaded the now-removed refusal vector.

## Measured performance

Warmed decode used three prompts (explanation, code, planning), three trials
each, 192 fixed output tokens, temperature zero, no prompt-cache reuse and
`ignore_eos`. Rates are llama.cpp's server-side token counts over its measured
generation time.

| Metric | Final 240K profile |
|---|---:|
| Decode mean | **33.80 tok/s** |
| Decode median | 34.39 tok/s |
| Decode range / stdev | 32.04–34.85 / 1.09 tok/s |
| MTP draft acceptance | 75.73% |
| Prefill, 436 tokens | **257.13 tok/s** (median latency 1.690 s) |
| Prefill, 1,589 tokens | **314.78 tok/s** (median 5.051 s) |
| Prefill, 6,197 tokens | **377.93 tok/s** (median 16.387 s) |

Three trials were run at each prompt length. Raw results are in [`data/v0.2/`](data/v0.2/).

### Why this is the default rather than the fastest arm

The speed/context frontier is real. Removing more expert layers from the GPU
buys context at a modest decode cost:

| Context | KV | MoE layers on CPU | Mean decode tok/s | Note |
|---:|---|---:|---:|---|
| 22,528 | F16 | 4 | ~50.0 | Fast, but too small for the agent in practice |
| 65,536 | F16 | 10 | 41.88 | Full-precision KV, 64K |
| 131,072 | q8_0 | 10 | 40.82 | 128K fits |
| 143,360 | q8_0 | 11 | 40.16 | 140K |
| 159,744 | q8_0 | 12 | 38.80 | 156K |
| 176,128 | q8_0 | 13 | 38.78 | 172K |
| 192,512 | q8_0 | 14 | 37.86 | 188K |
| 262,144 | q8_0 | 19 | 33.74 | Fits, but only ~66 MiB VRAM free: rejected as unsafe default |
| **245,760** | **q8_0** | **19** | **33.80** | **Deployed; hundreds of MiB headroom** |

The 22K profile ran at ~50 tok/s but failed as an agent configuration: a coding
client's fixed prompt/tool overhead consumed ~17K tokens before the user typed
anything. The large-context profile is slower per token yet far more useful.

### Rejected approaches

* **Host-RAM KV cache (`-nkvo`).** With four CPU expert layers it fit, but decode
  collapsed to **4.9–5.1 tok/s**. With two layers it failed during MTP context
  allocation. Keeping KV on the GPU in q8_0 was dramatically faster.
* **Longer MTP drafts.** `--spec-draft-n-max 2` reached ~40 tok/s at the old
  profile; lengths 3/4/5 fell to 38.2/32.7/30.4. One draft token was best here.
* **Higher MTP probability thresholds.** Raised acceptance statistics without
  improving end-to-end throughput.
* **256K at the reliability edge.** It completed a short trial but left only
  66 MiB free after warm-up. The default was reduced to 240K.
* **Older local forks.** One custom LUT build loaded the GGUF but ran around
  2.8 tok/s on this Qwen4 variant; another could not load the tensor layout.
  Neither is part of the v0.2 release artifacts.

## Long-context validation

On a fresh q8_0 cache, a **75,336-token** archive prompt contained three unique
records at roughly 25%, 50%, and 75% depth. Qwen4 returned all three exact tags
in order and stopped normally.

| Measurement | Result |
|---|---:|
| Prompt tokens, cache miss | 75,336 |
| Prefill wall time | 304.48 s |
| Average prompt throughput | 247.43 tok/s |
| Final answer | 66 tokens, all three exact tags present |
| Average decode on that short answer | 23.77 tok/s |
| VRAM before / after | stable at 15,892 MiB used, 378 MiB free |
| Server restarts | 0 |

Starting prefill was around 340 tok/s and declined to about 250 tok/s near
75K. A fresh huge prompt is therefore a multi-minute operation on this card.
Prefix caching makes follow-up turns much cheaper; a warmed small request took
seconds rather than minutes.

Raw result: [`data/v0.2/long-context-validation.json`](data/v0.2/long-context-validation.json).
This is a retrieval/coherence check, **not** a claim that q8_0 KV is lossless
for every workload. q8_0 was chosen because F16 KV cannot hold this window at
useful occupancy on a 16 GiB card.

## Agent use: OMP at 240K

The motivating workload was OMP 19.4.8 using a local coding model. Three
separate limits had to be fixed; increasing `n_ctx` alone was not enough.

1. **Client window must match the server.** The custom OMP model was updated
   from `contextWindow: 22528` to `245760`. A stale 32K advertisement against a
   22K server is also wrong; both sides must agree.
2. **Output budget is separate from prompt capacity.** OMP's `maxTokens` was
   only 8,192 while the model's high thinking effort could spend the entire
   budget on hidden reasoning. Three requests each generated exactly 8,192
   tokens and stopped with `length` and no answer; one took 335.6 s. Raising
   `maxTokens` to **65,536** gives reasoning plus final text room inside the
   240K window.
3. **Finite windows still need working memory.** We enabled OMP's
   notes-backed context management (`context_notes`, `new_context`, and
   recoverable `history://current/full`), added a short user-level
   `AGENTS.md` pointer to a local working wiki, and recorded durable host and
   project facts there. This keeps plans and state outside hidden reasoning.
4. **The model's reasoning must actually be intact.** The refusal vector was
   the hidden blocker. OMP could send `high` effort correctly, but the served
   model with the vector still degenerated. Removing the vector restored
   coherent thinking, tool calls, and recovery from a failed test. `low` and
   `thinking off` were interim workarounds, not the final configuration.

The corrected OMP configuration pins the model role to `:high`, sets Qwen4's
official thinking-mode sampling (`temperature=1.0`, `top_p=0.95`, `top_k=20`,
`min_p=0.0`, `presence_penalty=0.0`, `repetition_penalty=1.0`), and leaves
intent tracing off. Qwen's model card recommends `high` for ordinary tasks and
warns that lower effort can increase retries and overall agent latency.

Observed after those fixes:

* OMP searched and read the local wiki through Qwen4 tool calls and answered
  questions from it.
* `context_notes` wrote a working note and read it back through real tool calls.
* After more than an hour of real use, the P100 stayed healthy with zero
  restarts and the conversation reached **104,850 tokens** without truncation
  — about 42.7% of the 240K window. Shorter intermediate turns reached 81,735
  and 104,400 tokens.
* In a fresh controlled coding repair, the corrected production model made an
  initially incomplete edit, observed the failing test, issued a corrective
  tool call, reran the suite, and returned the correct answer. All four tests
  passed when verified independently. A second production check issued a bash
  tool call and correctly reported **4 tests passed, 0 failed**.

Sanitized starting points and the upstream research notes are in
[`docs/OMP-AGENT.md`](docs/OMP-AGENT.md), [`examples/`](examples/), and
[`docs/v0.2/UPSTREAM-OMP-RESEARCH.md`](docs/v0.2/UPSTREAM-OMP-RESEARCH.md).
They contain no API credentials or private conversation data.

## Reproduce or inspect

* Reasoning-fix evidence and corrected configuration: [`docs/V0.2.1-REASONING-FIX.md`](docs/V0.2.1-REASONING-FIX.md)
* Full v0.2 report and caveats: [`docs/V0.2-240K.md`](docs/V0.2-240K.md) (speed/capacity record; its vector and low-effort choices are superseded by the correction above)
* Agent integration and upstream OMP research: [`docs/OMP-AGENT.md`](docs/OMP-AGENT.md)
* Config templates: [`examples/`](examples/)
* Benchmark/validation clients: [`tools/bench_http.py`](tools/bench_http.py), [`tools/validate_long_context.py`](tools/validate_long_context.py)
* Raw final JSON and CSV: [`data/v0.2/`](data/v0.2/)
* Historical kernel work: [`docs/V0.1-README.md`](docs/V0.1-README.md), [`patches/`](patches/), [`docs/FINDINGS.md`](docs/FINDINGS.md)

The v0.2 deployment was measured on one machine, with other GPU renderers
paused and with the model already local. It does not
redistribute model weights. See the v0.2 report for the exact environment,
sampling settings, failures, and the boundary between measured facts and
operational guidance.

## License and provenance

Repository code and original notes are MIT-licensed as in [LICENSE](LICENSE).
Qwen4-35B-A3B weights are upstream Apache-2.0; the v0.1 kernel work credits its
upstream authors in the archived README. OMP is a separate open-source project;
its v19.4.8 documentation was consulted at the matching GitHub tag and is cited,
not bundled as project code.

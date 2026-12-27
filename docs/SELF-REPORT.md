# Self-report: what the model thinks it needs

> **Historical v0.1 appendix.** This records the earlier IQ4_XS/LUT deployment. The v0.2 work
> revisited agent usability with a much larger KV-backed window; see [V0.2-240K.md](V0.2-240K.md).

Asked Qwen4-35B-A3B, through its own endpoint, to rank what would most improve its usefulness in
*this* deployment. Verbatim, unedited. Below it: what we measured against each claim.

> **1. (d) More reliable tool calling**
> At 4.25 bits on 3B active parameters, format drift and malformed JSON are likely constant
> friction. Every agent turn that crashes on a bad tool call is a wasted round-trip, and in a
> file/terminal harness those failures cascade — a bad `cd` or file write poisons subsequent steps.
> This is the single biggest multiplier on everything else.
>
> **2. (c) Faster decoding**
> A P100's FP16 throughput (~10 TFLOPS) with no tensor cores means memory-bandwidth-bound decode is
> already slow, and quantization overhead (dequant ops) adds further latency. In an interactive
> agent loop where each step is sequential, wall-clock time compounds linearly with task length —
> doubling decode speed effectively doubles the tasks I can complete per session.
>
> **3. (b) Higher weight precision**
> Going from 4.25 to, say, 5 or 6 bits would reduce the quality tax on reasoning,
> instruction-following, and especially the structured output needed for tool calls. The gains are
> real but incremental — the model is already functional at this precision; it just makes mistakes
> more often.
>
> **4. (a) More context window**
> 32k is already sufficient for most single-session agent tasks (a few file reads, terminal
> history, and working memory). Diminishing returns kick in hard past that unless you're routinely
> loading entire codebases, which a lean harness isn't designed for.
>
> **5. (e) More host RAM**
> At 3B active parameters, the hot path fits comfortably in 16 GB VRAM. Host RAM only matters for
> KV-cache offload or swapping, and 31 GB already provides headroom. This would be the last thing
> I'd ask for.
>
> ## What I'd add instead: Speculative decoding / a draft model
> A small, fast draft model (e.g., a 0.5B quantized to 4 bits) running alongside the main model
> would let me verify multiple tokens per forward pass, effectively multiplying decode throughput
> 2–3× without changing the main model's quality or memory footprint. On bandwidth-bound hardware
> like a P100, this is the highest-leverage trick available — it attacks the exact bottleneck
> (memory bandwidth per token) rather than working around it.

## Scoring the self-report against the measurements

| claim | verdict |
|---|---|
| tool calling is the biggest multiplier | **plausible, untested here.** The one agent-run we did was clean (5 API calls, 7 tool calls, 0 malformed JSON), so we have no failure rate to rank it by. It is a reasonable guess, not evidence. |
| faster decoding | **right, and it is the hard one.** 33 tok/s on 3 B active params is ~46 GB/s effective. The wall is sm_60 instruction throughput, not bandwidth. |
| higher precision | **reasonable.** No measurement here, but 4.25 bpw is where the UD mix sits. |
| context is nearly enough | **agrees with our data.** 383 s TTFT at 23.9k tokens means context is limited by patience, not the window. |
| **host RAM is the last thing it needs** | **wrong, and confidently so.** 31 GB of weights against 26 GB of page cache: the model evicts itself, the first prompt measured 23.3 tok/s / 244 s TTFT against 334 / 17 s warm, and this box OOM-killed `llama-server` mid-benchmark. Host RAM is the *first* thing. |
| **speculative decoding would multiply decode 2–3x** | **measured, and false here.** MTP with 56% draft acceptance ran at **18.0 tok/s against a 31.9 control**, −44%. On Pascal the verify batch re-runs the Gated DeltaNet state update through the slow batch path. |

The interesting part is not that a model guesses wrong about hardware — it is which way it guesses.
It reasons from the textbook: bandwidth-bound decode, so speculate. On this card, with this
architecture, speculation costs more than it saves and the host is the actual constraint. That is
exactly the class of thing that has to be measured rather than asked.

**Do not cite this page as a finding.** It is the model's opinion, recorded because it is a useful
prompt for what to try next — and because two of its six claims turned out to be checkable, and both
were wrong.

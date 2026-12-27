# Running a coding agent on local Qwen4: OMP 19.4.8 notes

These are integration notes from the v0.2 deployment, not a claim that OMP is
the only suitable client. Any OpenAI-compatible client needs to get three
independent budgets right: **input context**, **output tokens**, and **working
memory/latency policy**.

## 1. Point the provider at the P100

The OMP custom model configuration used here (replace the host with your LAN
address or DNS name):

```yaml
# ~/.omp/agent/models.yml
providers:
   qwen4-abl:
      baseUrl: http://<p100-host>:8111/v1
      api: openai-completions
      apiKey: local
      models:
         - id: qwen4-35b-a3b-unc
           name: Qwen4-35B-A3B (P100, 240K)
           contextWindow: 245760
           maxTokens: 65536
```

`apiKey: local` is only a placeholder for a server without authentication; do
not expose an unauthenticated llama-server to untrusted networks. For a fresh
terminal/agent, also map the model roles to this selector. A reproducible
starting template is in [`examples/omp-models.example.yml`](../examples/omp-models.example.yml).

Check what the client actually loaded:

```text
omp models qwen4-abl --json
```

It should report `contextWindow: 245760`, `maxTokens: 65536`, and reasoning
enabled. The server `/props` should report `n_ctx: 245760`.

## 2. Input window: do not confuse the model limit with the usable agent limit

On this Qwen4 quantization, OMP's fixed system/tool/project prompt occupied
about **17K tokens before any user message**. Advertising only 22–32K left
almost no working room. In a real conversation at 97.4% of a 23K window, OMP's
fallback handoff summarization also ran out of output budget; the model could
not answer and could not summarize enough to recover.

The P100 was reconfigured for a 245,760-token window and OMP's `contextWindow`
was updated to the same number. After restoring the real conversation, OMP
reported 9.2% of 246K used, leaving roughly 223K tokens free. The same session
later reached **104,850 tokens** in actual use without truncation or a backend
restart.

Client and server limits are a pair. Do not raise one alone.

## 3. Output tokens: reasoning is charged inside `maxTokens`

The first agent-ready attempt still failed after the window increase. The P100
logs showed three requests that each generated **exactly 8,192 tokens** and
stopped with `length`, producing only hidden reasoning and no final answer or
tool call. OMP reported that length-stop recovery gave up after three attempts.

The server had no output cap (`max_tokens: -1`, `n_predict: -1`); OMP's custom
model advertised only 8,192 output tokens. That was smaller than the reasoning
budget available to a `high`/`xhigh` thinking mode.

Fixes in the client:

```yaml
# model entry
maxTokens: 65536

# ~/.omp/agent/config.yml
defaultThinkingLevel: low
```

The Qwen4 chat template supports `low`, `high`, and `xhigh` reasoning effort
(`off` via explicit request). Low is a good interactive default for this
24–34 tok/s hardware. Use high/xhigh only when the work justifies a longer
wait. If an existing saved session still shows `[high]` after changing the
default, launch explicitly:

```text
omp --continue --thinking low
```

or change effort with Shift+Tab. In the fixed deployment, a low-effort test
generated 160 tokens in 5.03 s decode (~31.6 tok/s), far under the cap.

## 4. Working memory: notes and external references survive finite windows

A larger context is not permanent memory. OMP 19.4.8 has an opt-in
**Notes-backed context windows** mode:

```yaml
compaction:
   experimentalContextManagement: true
```

Enabled and exercised in this deployment:

* `context_notes` stores a replaceable working notebook (up to 16,384 UTF-8
  bytes). A real tool test wrote a value and read it back.
* `new_context` requests a safe rollover without asking an overfull model to
  summarize itself.
* Original messages/tool results remain accessible through `read`/`grep` on
  `history://current/full`, with narrow range selectors available.
* These are still the model's responsibility to use well. Notes are working
  state, not ground truth.

For durable facts, the deployment also kept a small local Markdown wiki with a
keyword-search script, initialized it as a local Git repository, and loaded a
short user-level `~/.omp/agent/AGENTS.md` pointer into OMP sessions. The agent
searched/read the wiki through real tool calls; the wiki was not pasted into
every prompt. Keep secrets and private transcripts out of such references.

A minimal pointer pattern is:

```markdown
# Working reference
For substantial tasks, read `<workspace>/wiki/index.md`, then search or open
only the relevant pages. Treat wiki facts as dated; verify live state.
Keep current-task state in the plan and context_notes. When you learn a durable
fact or fix, update the relevant wiki page and add a short log entry.
Do not inline the whole wiki or use @ imports for optional pages.
```

## 5. Practical latency expectations

On the final P100 profile:

* warmed short decode was **33.80 tok/s mean** across fixed benchmarks;
* real long-form turns ran at roughly 24–32 tok/s depending on context/content;
* a cold 75K-token prefill consumed **~5 minutes** of GPU time;
* a fresh low-effort agent check paid ~70 s mainly for cold prompt processing,
  then generated 160 tokens in ~5 s;
* cached continuations only process new suffix tokens, which is why prefix
  caching and stable prompt prefixes matter.

The source configuration intentionally has a small verification surface:
ordinary chat, exact long-context retrieval, and tool calling (file read/write,
weather function schema, notes). It is not an evaluation of every OMP feature
or every coding benchmark.

## 6. Further reading

* [`V0.2-240K.md`](V0.2-240K.md) — server capacity/speed evidence
* [`v0.2/UPSTREAM-OMP-RESEARCH.md`](v0.2/UPSTREAM-OMP-RESEARCH.md) — summarized official OMP documentation at the installed release tag
* [`examples/`](../examples/) — sanitized config templates

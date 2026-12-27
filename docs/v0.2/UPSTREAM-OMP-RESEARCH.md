# Upstream OMP research notes (v19.4.8)

> **Later correction:** the effort recommendation derived from early testing
> (low effort / thinking off) was wrong for actual coding work. Qwen's own
> model card recommends high effort for normal tasks and warns that low effort
> can increase agent failures and retries. The final verified configuration
> uses high effort and plain Q2_K without the refusal vector. The upstream OMP
> research below remains a dated record of client behavior at v19.4.8; see
> [the reasoning-fix report](../V0.2.1-REASONING-FIX.md) for the final recipe.

Summarized 2026-12-26/27 from the public `can1357/oh-my-pi` repository at the
installed release tag. These are third-party project documents, not this
repository's code or a guarantee of behavior in every version. Links were
checked at that tag.

## Primary sources

* [Compaction and branch summaries](https://github.com/can1357/oh-my-pi/blob/v19.4.8/docs/compaction.md)
* [Context files and AGENTS.md discovery](https://github.com/can1357/oh-my-pi/blob/v19.4.8/docs/context-files.md)
* [Settings reference](https://github.com/can1357/oh-my-pi/blob/v19.4.8/docs/settings.md)
* [Session operations](https://github.com/can1357/oh-my-pi/blob/v19.4.8/docs/session.md)

## Why emergency compaction failed at a tiny local window

OMP can perform context maintenance after an incomplete/length stop, provider
overflow, a threshold crossing, or at safe mid-turn boundaries. Its fallback
order in this release was `remote, snapcompact, handoff, shake, soft`.

For self-hosted Qwen4:

* provider-native **remote** compaction is not provided by llama.cpp;
* **snapcompact** requires a vision-capable model, while this endpoint reports
  text-only;
* **handoff** asks the model to generate a summary, and a model already
  saturated at its window/output budget can truncate that too;
* **shake** removes eligible bulky tool output but cannot invent room when
  system prompt plus retained history exceeds the window;
* **soft** likewise cannot reduce below fixed overhead.

The durable fixes were a genuinely larger KV-backed window, enough output
budget for the selected reasoning effort, and external working memory.

## Notes-backed context windows

Enable:

```yaml
compaction:
   experimentalContextManagement: true
```

The documentation describes:

* `context_notes`: reads the current notebook without text, replaces it when
  given text, clears with empty text. Revisions are journal entries; only the
  latest visible revision is injected. Replacement limit **16,384 UTF-8 bytes**.
* `new_context`: requests rollover at the next safe tool boundary, retaining
  recent complete tool exchanges and the notebook without a summarizer call.
* A once-per-window reminder near threshold asks the model to preserve state.
* `read`/`grep` can access raw history through `history://current/full`, with
  stable entry IDs/boundaries and range selectors such as
  `history://current/full:1-200`.
* Experimental rollover requires the effective tool set to include
  `context_notes`, `new_context`, `read`, and `grep`.

It is explicitly experimental; notebook quality is the model's responsibility.
In the local deployment a `context_notes` write/read test succeeded. This wiki
and the notes mechanism are complementary: notes are working state, versioned
reference pages are durable facts.

## Context files

Relevant user/project instruction files are automatically discovered and
injected. A short user-level native file is `~/.omp/agent/AGENTS.md`; project
forms include `AGENTS.md` and native `.omp/AGENTS.md`.

An `@path` token expands inline recursively and costs prompt tokens every
request. Use ordinary links for optional reference material and let the agent
search/read on demand instead of importing a whole wiki into the system prompt.

## Settings used or checked in the deployment

| Setting | Effective value/use |
|---|---|
| `extendedContext` | true |
| `memory.backend` | local summary backend |
| `memories.enabled` | false (background rollout not used here) |
| `autolearn.enabled` | true; standing lesson-capture guidance |
| `autolearn.autoContinue` | false; no hidden extra turn automatically |
| `compaction.experimentalContextManagement` | true in final agent setup |
| `compaction.thresholdPercent` | 70% of the configured context window |
| `compaction.supersedeReads` | true; re-reading can prune stale duplicate output |
| `compaction.dropUseless` | true; prune results marked useless after consumption |
| `defaultThinkingLevel` | configured to low for this 33 tok/s interactive setup |
| `maxTokens` | 65,536 for Qwen4 v0.2; must exceed reasoning plus final answer |

`omp config list --json` exposes the effective schema on an installed version;
setting names can differ across releases. Several of these knobs came from the
client's reported schema rather than from a claim that every knob was
experimentally ablated.

## Reproducibility boundary

The upstream project evolves quickly (the installed 19.4.8 reported a newer
release available). This repository pins documentation links to the installed
tag instead of recommending a blind upgrade mid-experiment. Only the behaviors
listed in [OMP-AGENT.md](../OMP-AGENT.md) were exercised locally; other
features and versions require their own validation.

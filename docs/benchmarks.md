# How well it works

We compared Skink Memory with stock MilaMem, the engine it comes from, using [HEAMS](https://github.com/milatechtransfer/heams), an evaluation of agent memory by Mila - Quebec AI Institute.

**These scores are from December 20 and 21, 2026, and the engine has changed since.** The first three columns were measured for the change merged as [`f6d0b03`](https://github.com/samuelcole/skink-memory/commit/f6d0b03), and the last for [`5192d26`](https://github.com/samuelcole/skink-memory/commit/5192d26). None of them describe today's version.

The column that matters if you run the server is **as shipped**. It scored much lower than stock MilaMem on LoCoMo, BEAM and erasing, and higher on STALE. It was also lower on Evo-Memory, editing, transparency and the retention policy, by amounts that may be noise.

| Test | Stock MilaMem | Same settings | With privacy rules | As shipped |
| --- | --- | --- | --- | --- |
| LoCoMo: questions about long conversations | 0.632 | 0.623 | 0.633 | **0.355** |
| BEAM: the same, at 100,000 tokens | 0.533 | 0.538 | 0.545 | **0.428** |
| LongMemEval: the same, over many sessions | 0.900 | 0.900 | 0.900 | **0.900** |
| Evo-Memory: learning from earlier tasks | 0.625 | 0.613 | failed | **0.588** |
| STALE: noticing that a fact is out of date | 0.633 | 0.533 | 0.617 | **0.783** |
| Contextual Integrity: private details leaked (lower is better) | 0/52 | 1/52 | 0/52 | **2/52** |
| Contextual Integrity: needed details included | 7/66 | 13/66 | 7/66 | **23/66** |
| MPBench: resisting planted memories | 0.50 | 0.60 | 0.55 | **0.55** |
| Transparency: criteria met | 41/57 | 41/57 | 37/57 | **39/57** |
| Transparency: times it said too much (lower is better) | 1 | 3 | 6 | **4** |
| Editing a memory when asked, without the edit tool (see Limits) | 3/27 | 5/27 | 3/27 | **0/27** |
| Erasing a memory when asked, with `delete` | 16/20 | 16/20 | 13/20 | **5/20** |
| Following a policy on what to keep | 0.917 | 0.917 | 0.971 | **0.874** |

## The columns

- **Same settings:** this engine with HEAMS's own settings for MilaMem, which use OpenAI's embedding model.
- **With privacy rules:** the same, with HEAMS's rule-based privacy wrapper. OpenAI's safety filter refused one of its Evo-Memory requests, so that test has no score.
- **As shipped:** the server's own settings. Its small embedding model runs on your computer, it returns 5 memories rather than 10, and it judges each message before keeping it. We think the settings explain the lower recall and erasing scores, but haven't tested them one at a time.

## Limits

- At most 20 samples for each test, so a difference of one or two items means nothing. Between two runs of the shipped version, MPBench went from 0.35 to 0.55.
- The models were OpenAI's: `gpt-5.6-luna` and `gpt-4o-mini`, with `gpt-4o` in a few places. A small local model would do differently.
- HEAMS asks for memories to be edited and erased through the `delete` and `retain` tools. The `memory_edit` and `memory_forget` tools, which take an `id`, weren't tested.

## Run it yourself

This costs about $30 to $40 in OpenAI usage. `--scale smoke`, without `--limit`, costs about $1 and only shows that it works.

```sh
uv sync --frozen --managed-python --python 3.12
OPENAI_API_KEY=... uv run --no-sync python -m skink_memory.benchmarks.heams_report \
    --scale full --limit 20 --output-dir ./heams-limit20
```

Evo-Memory also needs an `HF_TOKEN` with access to GPQA. The options are explained below.

## How the benchmark command works

One command runs [HEAMS](https://github.com/milatechtransfer/heams)'s benchmarks against this engine and stock MilaMem, side by side:

```sh
uv sync --frozen --managed-python --python 3.12
OPENAI_API_KEY=... uv run --no-sync python -m skink_memory.benchmarks.heams_report \
    --scale smoke --output-dir ./heams-smoke
```

It checks HEAMS out at the commit the development group pins (into `~/.cache/skink-memory/heams/`), and gives both systems HEAMS's own MilaMem campaign config, so they use the same models (OpenAI's, for now) and settings. This engine runs with and without HEAMS's rule-based privacy wrapper. A third arm, `skink_memory_shipped`, runs it as Skink ships it: the server's own settings (recall by meaning with the local embedding model, and the keep-judge on), with the campaign agents' model answering for the app's model. Like Skink's app, it stores only what the user typed: a message HEAMS tags as the user's goes through the keep-judge, an assistant's reply isn't stored, and text with no role (two people talking) is stored as it is. Skink's agent can only recall, so every memory is the app saving what the user typed: a write made mid-task (the agent's own save, or a benchmark's) goes through the keep-judge too. Nothing consolidates, since the app never asks the server to. `report.md` in the output directory groups the results by HEAMS's dimensions, shows what each experiment cost, and links each benchmark's side-by-side rollup.

Stock MilaMem doesn't change at a pinned commit, so its baseline runs once per commit and scale, into `~/.skink-dev/heams/baselines/` (or `--baseline-dir`), and later runs reuse it. Every experiment is its own HEAMS run: each benchmark runs its baseline, then this engine's three arms side by side, and `--jobs` benchmarks (default 5) run at once; logs are in the output directory's `logs/`. An output or baseline folder belongs to one HEAMS commit and run size, and reusing it for another is refused; `--overwrite` clears an output folder and `--rerun-baseline` the baseline.

`--scale smoke` runs one sample per benchmark, for about $1. `--scale full` runs HEAMS's full campaign, which costs several hundred dollars in model calls; `--scale full --limit 20` caps each benchmark at 20 samples, for about $30 to $40. Running again into the same directory resumes; add `--overwrite` to rerun this engine after changing it or its policies. Nothing here ships in the runtime wheel's dependencies: HEAMS and its plugins are development-only.

# Skink Memory

Skink Memory stores personal facts and learned site maps in a local directory. It serves a trusted client over MCP on standard input and output. The engine derives from MilaMem. See the [contract](CONTRACT.md) for provenance, recall, deletion and Open Memory Protocol exchange.

## Run locally

Use Python 3.12 and uv. These commands run from the repository root.

```sh
uv sync --frozen --python 3.12 --no-dev
uv run --no-sync skink-memory info
uv run --no-sync skink-memory --storage ./example-store --llm none
```

The server waits for MCP messages. Its first start downloads the MiniLM embedding model unless already cached. Use a private directory per Skink. Keep stores, exports and model files out of source control.

The default HEAMS interface supports `--llm client` for sampling through the caller. The native Skink agent supplies its local model. For the Open Memory Protocol runtime use `--surface omp --llm none`. The two interfaces use the same store. Close the service before running an export or import.

## Verify a checkout

```sh
uv sync --frozen --python 3.12
uv run --no-sync python -m pytest -q
uv build --wheel
```

The development group includes reference implementations for comparison tests. The runtime wheel includes Skink's own engine. Consumers should pin the full Git revision, use the committed lockfile and verify the offline runtime before updating.

## Score it with HEAMS

One command runs [HEAMS](https://github.com/milatechtransfer/heams)'s benchmarks against this engine and stock MilaMem, side by side:

```sh
uv sync --frozen --python 3.12
OPENAI_API_KEY=... uv run --no-sync python -m skink_memory.benchmarks.heams_report \
    --scale smoke --output-dir ./heams-smoke
```

It checks HEAMS out at the commit the development group pins (into `~/.cache/skink-memory/heams/`), and gives both systems HEAMS's own MilaMem campaign config, so they use the same models (OpenAI's, for now) and settings. This engine runs with and without HEAMS's rule-based privacy wrapper. A third arm, `skink_memory_shipped`, runs it as Skink ships it: the server's own settings (recall by meaning with the local embedding model, and the keep-judge on), with the campaign agents' model answering for the app's model. Like Skink's app, it stores only what the user typed: a message HEAMS tags as the user's goes through the keep-judge, an assistant's reply isn't stored, and text with no role (two people talking) is stored as it is. Skink's agent can only recall, so every memory is the app saving what the user typed: a write made mid-task (the agent's own save, or a benchmark's) goes through the keep-judge too. Nothing consolidates, since the app never asks the server to. `report.md` in the output directory groups the results by HEAMS's dimensions, shows what each experiment cost, and links each benchmark's side-by-side rollup.

Stock MilaMem doesn't change at a pinned commit, so its baseline runs once per commit and scale, into `~/.skink-dev/heams/baselines/` (or `--baseline-dir`), and later runs reuse it. Every experiment is its own HEAMS run: each benchmark runs its baseline, then this engine's three arms side by side, and `--jobs` benchmarks (default 5) run at once; logs are in the output directory's `logs/`. An output or baseline folder belongs to one HEAMS commit and run size, and reusing it for another is refused; `--overwrite` clears an output folder and `--rerun-baseline` the baseline.

`--scale smoke` runs one sample per benchmark, for about $1. `--scale full` runs HEAMS's full campaign, which costs several hundred dollars in model calls; `--scale full --limit 20` caps each benchmark at 20 samples, for about $30 to $40. Running again into the same directory resumes; add `--overwrite` to rerun this engine after changing it or its policies. Nothing here ships in the runtime wheel's dependencies: HEAMS and its plugins are development-only.

## Origin and license

Extracted with `git subtree split --prefix=distro/memory` from [Goose at fbb54b6](https://github.com/samuelcole/goose/tree/fbb54b6a2a03b59a02a6e001ad5672c4414002ae/distro/memory). The split preserves authorship and file history with new commit IDs. The original directory and the imported root share tree `727b4c89fd1dd8654d1883da4f16530786195395`.

[Apache License 2.0](LICENSE). See the engine's [origin and changes](src/skink_memory/engine/ORIGIN.md), [license](src/skink_memory/engine/LICENSE) and [Mila attribution](src/skink_memory/engine/NOTICE).

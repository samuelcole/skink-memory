# Skink Memory

Skink Memory gives an AI agent a memory of the person it works for. It runs on your computer as an [MCP](https://modelcontextprotocol.io) server and keeps everything in a folder you choose. Your program passes on what the person says. Later it asks a question, and gets back the memories closest in meaning, each with a record of where it came from.

## Try it

You need [git](https://git-scm.com) and [uv](https://docs.astral.sh/uv/), about 1.5 GB of disk and a network connection for the first run. There's no account, API key or GPU, and nothing to pay for.

```sh
git clone https://github.com/samuelcole/skink-memory
cd skink-memory
uv sync --frozen --python 3.12 --no-dev
uv run --no-sync python examples/memory/memory.py
```

```
> remember I prefer taking the train.
Remembered.
> remember I live in Lisbon.
Remembered.
> recall Where do I live?
I live in Lisbon.
> list
1. I live in Lisbon.
2. I prefer taking the train.
> forget 2
Marked as forgotten.
```

Quit, start it again, and the memories are still there. The client is [about 125 lines of Python](examples/memory/memory.py). [Its guide](examples/memory/README.md) covers every command, moving memories to another folder, and what to do when something fails.

## How it works

```
 the person
     |
 your program  -- MCP over stdio -->  skink-memory  -->  a folder on your disk
     |                                     |
 your AI model  <--- optional: "is this worth remembering?"
```

- **Your program starts the server and is the only one that talks to it.** Don't hand all the tools to a model: some of them rewrite and forget memories. To let a model look things up, offer it `recall` alone.
- **Finding.** `recall` compares meanings, using a small embedding model that runs on your CPU. "Where do I live?" finds "I live in Lisbon."
- **Where it came from.** Each saved memory carries its provenance: whether the person typed it, or it was observed, inferred or overheard, and when. Your program supplies this, never the model, and `recall` returns it.
- **Correcting.** An edit replaces the old words with new ones. With a model attached, a new statement can also replace an older one that it contradicts. Recall stops returning the replaced words, but they stay on disk.
- **Forgetting** marks a memory. It doesn't erase it, and `recall` still returns it, marked, so your program has to leave it out. [What forgetting means](docs/forgetting.md) is worth reading before you promise anyone anything.
- **Judging.** With `--llm client`, the server asks your program's own model, through MCP sampling, what's worth keeping, what repeats or contradicts what, and whether a message holds a password. With `--llm none` there's no model: simple English rules decide, contradictions aren't noticed, and **nothing looks for passwords**.
- **Moving.** A store exports to and imports from the [Open Memory Protocol](https://github.com/The-AI-Disclosures-Project/Open-Memory-Protocol), an open format.

## Put it in your own agent

Any MCP client that can start a program and send `_meta` with a tool call will do. In Python, with the `mcp` package:

```python
server = StdioServerParameters(
    command="/path/to/skink-memory/.venv/bin/skink-memory",
    args=["--storage", "/path/to/a/private/folder", "--llm", "none"],
)
```

Before each reply, call `recall` with what the person just said, and give your model the results that aren't marked `forgotten`. After it, call `retain` with the person's own words and their provenance. [`memory.py`](examples/memory/memory.py) shows both calls, though it makes them when you type a command. Many ready-made chat apps can't send provenance, and `retain` refuses to save without it.

[CONTRACT.md](CONTRACT.md) is the full reference: every tool, limit and rule. If your model runs online, read what it says about `checked_only` first.

## What could you build?

- **A terminal notebook that answers questions about you.** This is the example above.
- **A chat assistant that knows you between conversations.** [Skink Gecko](https://github.com/samuelcole/skink-gecko), a browser, does this.
- **A small app to read, correct and forget what an assistant knows.** Only an idea, but the example already uses the four tools it needs.
- **A way to carry memories between assistants.** Only an idea. The export and import commands are here; the other assistant has to understand the same format.

## Skink Memory, skink-agent and Skink Gecko

They're separate projects. Skink Memory works with any program that follows its contract. [skink-agent](https://github.com/samuelcole/skink-agent) is an agent runtime that can use it, and doesn't have to. Skink Gecko is a browser that uses both. You don't need either of them here.

## More

- [What forgetting means](docs/forgetting.md)
- [How well it works](docs/benchmarks.md): scores beside stock MilaMem, including where it does worse
- [CONTRACT.md](CONTRACT.md), the technical reference
- [Contributing](CONTRIBUTING.md)

The engine comes from MilaMem, by Mila - Quebec AI Institute. MilaMem is part of [HEAMS](https://github.com/milatechtransfer/heams), their project for evaluating agent memory. [What we copied and changed](src/skink_memory/engine/ORIGIN.md) is listed in full.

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

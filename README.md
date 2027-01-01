# Skink Memory

Skink Memory gives an AI agent a memory of the person it works for. It runs on your computer as an [MCP](https://modelcontextprotocol.io) server and keeps everything in a folder you choose. Your program passes on what the person says. Later it asks a question, and gets back the memories closest in meaning, each with a record of where it came from.

## Try it

You need [git](https://git-scm.com) and [uv](https://docs.astral.sh/uv/getting-started/installation/), a Python installer. If you don't have uv, this installs it on macOS and Linux; open a new terminal afterwards:

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Setting it up downloads about 400 MB: the packages, a small embedding model that finds memories by meaning, and Python 3.12 if you don't have a recent one. Together they take about 1.5 GB of disk. We measured this on Linux; other systems differ a little. There's no account, API key or GPU, and nothing to pay for.

```sh
git clone https://github.com/samuelcole/skink-memory
cd skink-memory
uv sync --frozen --python ">=3.12.6,<3.13" --no-dev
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

Type `quit`, start it again, and `list` still shows Lisbon. The client is [about 125 lines of Python](examples/memory/memory.py). [Its guide](examples/memory/README.md) covers every command, moving memories to another folder, and what to do when something fails.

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
- **Clearing browser history** can erase browsing memories, including the original words and the embedding cache. See [`memory_clear_browsing`](CONTRACT.md#the-persons-list). Copies already exported are separate.
- **Forgetting** marks a memory. It doesn't erase it, and `recall` still returns it, marked, so your program has to leave it out. [What forgetting means](docs/forgetting.md) is worth reading before you promise anyone anything.
- **Judging.** With `--llm client`, the server asks your program's own model, through MCP sampling, what's worth keeping, what repeats or contradicts what, and whether a message holds a password. With `--llm none` there's no model, and simple English rules decide. They turn away most questions and a few stock phrases, and keep the rest as typed. Contradictions aren't noticed, and **nothing looks for passwords**.
- **Moving.** A store exports to and imports from the [Open Memory Protocol](https://github.com/The-AI-Disclosures-Project/Open-Memory-Protocol), an open format. When restoring into a store with no memories, a typed request to forget that the export records as matched stays out of automatic AI prompts.

## Put it in your own agent

Any MCP client that can start a program and send `_meta` with a tool call will do. This is a whole program in Python, with the `mcp` package. It saves one thing and finds it again. Put your own paths in it, save it as `try.py`, and run it with the Python that `uv sync` set up: `/path/to/skink-memory/.venv/bin/python try.py`.

```python
import asyncio
from datetime import datetime, timezone

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

server = StdioServerParameters(
    command="/path/to/skink-memory/.venv/bin/skink-memory",
    args=["--storage", "/path/to/a/private/folder", "--llm", "none"],
)


async def main():
    async with stdio_client(server) as streams, ClientSession(*streams) as session:
        await session.initialize()

        # Provenance: where the words came from. Your program fills this in, never the model.
        provenance = {
            "source": "user_turn",  # the person typed it
            "chat_id": "chat-1",  # your own name for the conversation
            "at": datetime.now(timezone.utc).isoformat(),
            "site": None,
            "fragment": None,
        }
        saved = await session.call_tool(
            "retain", {"content": "I live in Lisbon."}, meta={"skink/provenance": provenance}
        )
        if saved.isError:
            raise RuntimeError(saved.content[0].text)

        found = await session.call_tool("recall", {"query": "Where do I live?"})
        for memory in found.structuredContent["memories"]:
            if not memory.get("forgotten") and memory["score"] >= 0.25:
                print(memory["content"])


asyncio.run(main())
```

In an agent, call `recall` with what the person just said before each reply, and give your model what passes that check. After the reply, call `retain` with the person's own words.

`recall` always returns its closest memories, even when none of them fits, so your program needs a lowest `score`. skink-agent uses 0.25. It's a starting point, not a rule: try it on your own questions.

Three things to know before you build on it:

- **Without a model, repeats pile up.** Run the program twice and it prints Lisbon twice. With `--llm client`, your model notices repeats.
- **A typed request to forget is saved too,** as "The user asked to forget Biscuit." `recall` can return that sentence, name included. [What forgetting means](docs/forgetting.md) says what to do about it.
- **Each new folder downloads the embedding model again,** about 90 MB. Set `SENTENCE_TRANSFORMERS_HOME` to one folder, in the `env` you give the server, to share it.

Many ready-made chat apps can't send provenance, and `retain` refuses to save without it.

[CONTRACT.md](CONTRACT.md) is the full reference: every tool, limit and rule. If your model runs online, read what it says about `checked_only` first: it makes `recall` leave out memories that no model has checked for passwords.

## What could you build?

- **A terminal notebook that answers questions about you.** This is the example above.
- **A chat assistant that knows you between conversations.** [Skink Gecko](https://github.com/samuelcole/skink-gecko), a browser, does this.
- **A small app to read, correct and forget what an assistant knows.** Only an idea, but the example already uses the four tools it needs.
- **A way to carry memories between assistants.** Only an idea. The export and import commands are here; the other assistant has to understand the same format.

## Skink Memory, skink-agent and Skink Gecko

They're separate projects. Skink Memory works with any program that follows its contract. [skink-agent](https://github.com/samuelcole/skink-agent) is an agent runtime that can use it, and doesn't have to. Skink Gecko is a browser that uses both. You don't need either of them here.

## More

- [What forgetting means](docs/forgetting.md)
- [How well it works](docs/benchmarks.md): scores beside stock MilaMem, including where it does worse, and how to run them
- [CONTRACT.md](CONTRACT.md), the technical reference
- [Contributing](CONTRIBUTING.md)

The engine comes from MilaMem, by Mila - Quebec AI Institute. MilaMem is part of [HEAMS](https://github.com/milatechtransfer/heams), their project for evaluating agent memory. [What we copied and changed](src/skink_memory/engine/ORIGIN.md) is listed in full.

## Run the server by itself

Your program normally starts the server. To start it by hand, or see what it can do, run these from the repository root.

```sh
uv sync --frozen --python ">=3.12.6,<3.13" --no-dev
uv run --no-sync skink-memory info
uv run --no-sync skink-memory --storage ./example-store --llm none
```

The server waits for MCP messages. Its first start downloads the MiniLM embedding model unless already cached. Use a separate, private folder for each person. Keep stores, exports and model files out of source control.

By default it offers the tools in [CONTRACT.md](CONTRACT.md). With `--surface omp --llm none` it offers the Open Memory Protocol's own calls instead, over the same store. Close the service before running an export or import.

## Verify a checkout

```sh
uv sync --frozen --python ">=3.12.6,<3.13"
uv run --no-sync python -m pytest -q
uv build --wheel
```

The development group includes reference implementations for comparison tests. The runtime wheel includes Skink's own engine. Consumers should pin the full Git revision, use the committed lockfile and verify the offline runtime before updating.

## Origin and license

Extracted with `git subtree split --prefix=distro/memory` from [Goose at fbb54b6](https://github.com/samuelcole/goose/tree/fbb54b6a2a03b59a02a6e001ad5672c4414002ae/distro/memory). The split preserves authorship and file history with new commit IDs. The original directory and the imported root share tree `727b4c89fd1dd8654d1883da4f16530786195395`.

[Apache License 2.0](LICENSE). See the engine's [origin and changes](src/skink_memory/engine/ORIGIN.md), [license](src/skink_memory/engine/LICENSE) and [Mila attribution](src/skink_memory/engine/NOTICE).

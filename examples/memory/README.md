# The memory example

[`memory.py`](memory.py) starts a skink-memory server and talks to it over MCP. Run it from the repository root:

```sh
uv sync --frozen --python ">=3.12.6,<3.13" --no-dev
uv run --no-sync python examples/memory/memory.py
```

It takes some seconds to start, and prints a few lines about loading a model first. One may ask you to set an `HF_TOKEN`. You don't need one.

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
> edit 1 I live in Porto.
Updated.
> forget 2
Marked as forgotten.
> list
1. I live in Porto.
> recall How do I like to travel?
I live in Porto.
(Left out, marked as forgotten: 1)
```

- `list` shows the newest 100, newest first. `edit` and `forget` use the numbers from the last `list`.
- `recall` prints the closest memory, even if it isn't an answer, as at the end here. The server returns a list, with a score for each. Your program decides how close is close enough; [the README](../../README.md#put-it-in-your-own-agent) has a number to start from.
- The server returned the train memory too, marked `forgotten`, and "The user asked to forget that I prefer taking the train.", marked `forget_request`. This client leaves out both. Yours has to do the same.
- `restore` takes back the last `forget`.
- `quit`, start again, and `list`: it's all still there, in `examples/memory/memory-store/`. Use `--storage <folder>` for another place.

You can also ask in words. `remember Forget what I said about Biscuit.` marks the memories that name Biscuit, and saves the request itself, as "The user asked to forget Biscuit." `recall` returns that sentence too, name included, marked `forget_request`. [What forgetting means](../../docs/forgetting.md) explains the difference.

## Without a model, and with one

The example runs the server with `--llm none`, so there's nothing to set up. Simple rules, written for English, turn away most questions and a few stock phrases, such as "Good morning", and keep the rest as you typed it. They miss some small talk: "Thanks, that works!" is kept. Say you live in Lisbon and then that you live in Porto, and both are kept.

**Nothing looks for passwords in this mode.** What you type is saved as plain text.

With `--llm client`, the server asks your program's model instead, through MCP sampling. Your program passes a `sampling_callback` to `ClientSession`, sends each request to its model and returns the reply. Then the server keeps short facts rather than whole messages, notices repeats and contradictions, and cuts out the passwords the model spots. It can miss one. [CONTRACT.md](../../CONTRACT.md#transport-and-launch) has the details.

## Move the memories to another folder

Quit the example first. Then export the store, import it into a new folder, and open that:

```sh
uv run --no-sync skink-memory export --storage examples/memory/memory-store --out export.json
uv run --no-sync skink-memory import export.json --format omp --to milamem --storage examples/memory/memory-store-copy
uv run --no-sync python examples/memory/memory.py --storage examples/memory/memory-store-copy
```

`list` shows the same memories. The forgotten one came too, still marked, so `export.json` holds its words. Everything that arrives is recalled with the source `import`, because the server doesn't trust what a file says about itself.

## When something fails

- **"another process is using this memory storage":** one server at a time can use a folder. Quit the other one, or use another `--storage`.
- **The first start fails or hangs:** it downloads an embedding model of about 90 MB from Hugging Face. Check the network and start it again.
- **It's slow to start without a network:** it tries to reach Hugging Face several times before it uses its copy. Set `HF_HUB_OFFLINE=1` once the model is downloaded.
- **Every folder downloads the model again:** each store keeps its own copy. Set `SENTENCE_TRANSFORMERS_HOME` to one folder to share it. The example passes that on to the server; an MCP client of your own has to do so too.
- **`skink-memory` isn't found:** run the `uv sync` line above, from the repository root.

This example has been tried on macOS with Apple silicon and on Ubuntu 24.04 on ARM. Windows hasn't been tried.

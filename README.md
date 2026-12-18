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

## Origin and license

Extracted with `git subtree split --prefix=distro/memory` from [Goose at fbb54b6](https://github.com/samuelcole/goose/tree/fbb54b6a2a03b59a02a6e001ad5672c4414002ae/distro/memory). The split preserves authorship and file history with new commit IDs. The original directory and the imported root share tree `727b4c89fd1dd8654d1883da4f16530786195395`.

[Apache License 2.0](LICENSE). See the engine's [origin and changes](src/skink_memory/engine/ORIGIN.md), [license](src/skink_memory/engine/LICENSE) and [Mila attribution](src/skink_memory/engine/NOTICE).

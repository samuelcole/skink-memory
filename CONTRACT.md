# Skink memory contract

Any personal memory system can back Skink if it runs as an MCP server that speaks this contract. Swapping one in changes a command line, never goose or the desktop app. The four operations follow the HEAMS paper ([arXiv:2611.20144](https://arxiv.org/abs/2611.20144)): retain, recall, delete and consolidate.

## Who calls it

The desktop app's main process is the server's only client. The agent never reaches the server directly: in tools mode the app offers the agent a separate endpoint with `recall` alone. Pages and MCP App fragments reach nothing.

## Transport and launch

A stdio MCP server. Skink's reference server is launched as:

```sh
uv run --frozen --project distro/memory skink-memory \
  --backend <milamem|example> \
  --storage <dir> \
  --llm <any-llm model id | none> \
  --embedding st:all-MiniLM-L6-v2
```

- `--storage` holds everything the server keeps, including the cached embedding model. Deleting it forgets everything.
- `--llm none` means no model calls: retain stores text verbatim, and `consolidate` and `delete` work without a model or report that they can't. Any credential comes from the environment the app passes; the server never reads a keyring.
- Nothing leaves the machine except calls to the `--llm` model, and the one-time download of the `--embedding` model.
- A server answers `initialize` only once it can answer `recall` promptly. A local embedding model is loaded at startup, not on the first `recall`, because the app gives each turn's recall 2.5 seconds.

## Provenance

Every `retain` call must carry provenance in the request's `_meta`, set by the app, never by the agent:

```json
{
  "_meta": {
    "skink/provenance": {
      "source": "user_turn",
      "chat_id": "<goose session id>",
      "at": "<ISO-8601 UTC time>",
      "site": null,
      "fragment": null
    }
  }
}
```

- Over MCP, `source` must be `user_turn`. Any other source, missing provenance or malformed provenance is refused with `isError` and nothing is stored.
- Memories loaded with the import command (below) carry `"source": "import"`, with `chat_id` set to `"import"` and `at` set to the import time. Import isn't an MCP tool, so neither the agent nor a page can reach it.
- Provenance in tool arguments is ignored.
- Recalled memories return their provenance unchanged.

## Tools

| Tool | Arguments | Result (`structuredContent`) |
| --- | --- | --- |
| `retain` | `content`: string, 1–4000 chars | `{ "stored": boolean, "reason"?: string }` |
| `recall` | `query`: string, 1–1000 chars; `top_k`: integer 1–10, default 5 | `{ "memories": [{ "content": string, "provenance": <as above>, "score"?: number }] }` |
| `delete` | `query`: string, 1–1000 chars | `{ "result": string }` |
| `consolidate` | none | `{ "result": string }` |
| `map_get`, `map_put`, `map_delete`, `map_list` | see [Agent maps](#agent-maps) | |

- Every input schema sets `additionalProperties: false`.
- Content over a limit is refused, not truncated.
- Errors are `isError` results with a short message and no stack traces.
- A client checks `tools/list` for all four tools before use, and treats the server as unavailable otherwise.

## Agent maps

How a site works, learned from the user's own browsing ([agent-maps.md](../agent-maps.md)), is personal like a memory, so the server keeps it beside memories. It isn't a memory: a map is never embedded, recalled or consolidated, so turn recall can't return one.

These four tools are optional. A server without all four still meets this contract, and the app then keeps no maps. Like the others, only the app's main process calls them; the agent's recall-only endpoint never offers them, and pages reach nothing.

| Tool | Arguments | Result (`structuredContent`) |
| --- | --- | --- |
| `map_get` | `origin` | `{ "map": <current map> \| null }` |
| `map_put` | `origin`, `body`: the map as an object, at most 64,000 characters of JSON | `{ "stored": boolean }`: false when the body is unchanged |
| `map_delete` | `origin` | `{ "deleted": boolean }` |
| `map_list` | none | `{ "maps": [<current map>, ...] }` |

- `origin` is a bare `http` or `https` origin, such as `https://example.com`, with no path. Anything else is refused.
- A current map is `{ identifier, origin, revision, supersedes, created_at, provenance, body }`. `identifier` stays the same for an origin; each change gets a new `revision` that names the one it `supersedes`.
- `map_put` needs provenance in the request's `_meta`, like `retain`: `{ "source", "chat_id", "at" }`, where `source` is `app_learned`, `agent_saved` or `community`. Any other source is refused, `import` included: that's reserved for an import command, so an imported map can never pass as one the app learned.
- `map_delete` marks the current revision with `valid_until` instead of erasing it. A later `map_put` starts a new current revision.
- The server keeps a site's last 20 revisions and drops older ones for good. An export of maps is lossless only over what's kept.
- Storage: `<storage>/agent-maps/`, one JSON file per origin holding `{ identifier, origin, revisions }`, oldest revision first.

## Importing memories

To start a demo from the same memories in either backend, load a facts file, one fact per paragraph:

```sh
uv run --frozen --project distro/memory skink-memory import facts.md --to milamem --storage <dir> [--llm ...] [--embedding ...]
uv run --frozen --project distro/memory skink-memory import facts.md --to goose --goose-memory-dir <dir>
```

`--to goose` appends the facts to `<dir>/skink-import.txt` in the format goose's built-in memory extension reads. That extension loads every global memory into its instructions at startup. Pass goose's real global memory directory (`~/.config/goose/memory` on macOS) only on purpose; there is no default.

## Choosing a backend

The desktop app's `skinkMemory.backend` setting picks one memory system for new chats:

- `milamem` (the default) runs this server, in the mode set by `skinkMemory.mode`: `turn` (recall before each typed turn, retain after it), `tools` (the agent may call `recall`; retain still happens after each turn), or `both`. goose's built-in memory extension stays off for the chat.
- `goose` adds goose's built-in memory extension to the chat, and this server isn't used.
- `off` uses neither.

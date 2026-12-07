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

- Over MCP, `source` must be one of `user_turn`, `observed` or `inferred`. Any other source, missing provenance or malformed provenance is refused with `isError` and nothing is stored.
  - `user_turn` is what the user typed.
  - `observed` and `inferred` (SKK-57) are what the app learned from the user's own actions in the web pane, not from anything the agent did: `observed` is the app's own record of what ran; `inferred` is the agent's best guess, from that record, about what it says about the user. For both, `site` is the episode's main origin (a bare `http(s)` origin) rather than `null`.
  - All three are app-set only: the agent's own MCP endpoint offers `recall` alone, never `retain` (see "Who calls it" above), so none of the three sources is ever reachable from a model or a page.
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

- `recall` returns memories most relevant first. The app applies its own limits in that order, then shows the agent what's left newest first, by provenance `at`, so a later memory leads: a user overrides or retracts a memory by saying something newer. An imported memory is dated when it was imported.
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
- `map_put` needs provenance in the request's `_meta`, like `retain`: `{ "source", "chat_id", "at" }`, where `source` is `app_learned`, `agent_saved` or `community`. Any other source is refused, `import` included: only the import command brings maps in from a bundle, and it decides how they're labelled ([below](#exporting-and-importing-a-whole-store)).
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

## Exporting and importing a whole store

A MilaMem store moves between systems, losslessly, as an [Open Memory Protocol](https://github.com/The-AI-Disclosures-Project/Open-Memory-Protocol) bundle (editors' draft v0.6):

```sh
uv run --frozen --project distro/memory skink-memory export --storage <dir> [--out bundle.json]
uv run --frozen --project distro/memory skink-memory import bundle.json --format omp --to milamem --storage <dir> [--embedding ...]
```

These are commands, never MCP tools, so neither the agent nor a page can reach them. Run them while the app isn't using that storage.

- **What goes out:** a manifest and one OMP object per stored MilaMem record, and one per kept agent map revision (below). That covers deleted and superseded records, and the delete requests in MilaMem's raw log (`skink.raw_log`). Anything OMP doesn't define travels under `skink.*` keys. A store's `origin` is generated once and kept in `<dir>/skink-origin`.
- **Delete is not erasure.** A deleted memory is exported with its content and `valid_until` set to when it was deleted. A replaced one is named by its successor's `supersedes` link. Neither is ever recalled, before or after a round trip.
- **Nothing imported is trusted.** Every imported memory is recalled with `"source": "import"`, whatever the bundle claims. The object as it arrived is kept, so it exports again unchanged, with its `origin` and one `imported` provenance entry added. If an imported memory is later deleted or replaced here, its export says so under `skink.local`, so it stays retired after another round trip.
- **Identity:** `origin` plus `identifier`. Apart from a tombstone (below), an import never changes a memory already here.
  - The same content is reported `unchanged`, and different content is reported as a `conflict`.
  - A memory that claims this store's `origin` but isn't here is `rejected`, unless the store is empty. That exception lets you restore a backup into the same directory after its store files are lost. Restore your own backup first: whatever is imported into an empty store first takes its place.
  - A memory can retire itself, by `valid_until`, `skink.local` or its Skink status. A `supersedes` link retires another memory only when both are from the same import and the same origin. A link naming a different origin is ignored.
- **Forgetting:** Skink never forgets anything itself. It honours another system's tombstones: the forgotten content is erased from that origin's records and from the embedding cache, and an older copy of the memory is `omitted` on later imports. A delete request this store made itself keeps its text. A tombstone can't forget a memory this store made.
- **What's refused:** bodies that aren't `text/plain` or `text/markdown`, bodies over 4000 characters, and malformed fields (`provenance`, `links`, timestamps). Each is refused with a reason, never converted or truncated. A bundle that isn't an object with a `manifest` and a `memories` list is refused whole, and nothing changes.
- **The receipt:** import prints one JSON line per memory, with `outcome` accepted, unchanged, conflict, rejected, omitted or forgotten.
- **Agent maps** travel in the same `memories` list, one object per kept revision, so a map's history goes too, as far as the store keeps it.
  - An object is `media_type: application/json` with the map as a JSON string `body`. `skink.kind` is `"agent_map"`, `skink.origin` is the site, and `skink.map_identifier` is the map's identifier, the same for every revision of one site. `skink.provenance` is the revision's own provenance, unchanged. OMP `identifier` is the revision. Each revision `supersedes` the one before it, and a deleted revision carries `valid_until`. The site isn't put in OMP `path`, because a path's segments can't be empty (OMP I-19).
  - Import puts maps in the map store, never among memories, so turn recall can't return one.
  - Restoring into an empty store (no memories and no maps) brings maps back as your own, with their provenance unchanged. Any other import's maps arrive as `community`, in the store's provenance and on every entry in the body, with their `seen` marks dropped, as the app does when it imports a shared map. The object as it arrived is kept beside each revision either way, so it exports again, but with the provenance and body this store gave it: a community map stays community after a backup and restore.
  - An import never touches a site that already has a map here. Revisions already here are `unchanged`, and anything else for that site is a `conflict`, so a bundle's `supersedes` link never retires a revision learned here. A map that claims this store's `origin` but isn't here is `rejected` unless the store is empty, as for memories.
  - Refused with a reason: a site that isn't a bare origin, a body that isn't a JSON object or is over 64,000 characters, a missing map identifier, revisions that don't form one chain, one identifier naming two sites, and two maps for one site in one bundle.

## Choosing a backend

The desktop app's `skinkMemory.backend` setting picks one memory system for new chats:

- `milamem` (the default) runs this server, in the mode set by `skinkMemory.mode`: `turn` (recall before each typed turn, retain after it), `tools` (the agent may call `recall`; retain still happens after each turn), or `both`. goose's built-in memory extension stays off for the chat.
- `goose` adds goose's built-in memory extension to the chat, and this server isn't used.
- `off` uses neither.

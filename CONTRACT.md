# Skink memory contract

Any personal memory system can back Skink if it runs as an MCP server that speaks this contract. Swapping one in changes a command line, never goose or the desktop app. The four operations follow the HEAMS paper ([arXiv:2611.20144](https://arxiv.org/abs/2611.20144)): retain, recall, delete and consolidate.

## Who calls it

The trusted host starts the server. In Skink Gecko this is the native skink-agent process. In Goose it is the desktop app's main process, which can expose a separate recall-only endpoint in tools mode. The model has no direct access to this server. Pages and MCP App fragments reach nothing.

## Transport and launch

A stdio MCP server. Skink's own, skink-memory, is launched as:

```sh
uv run --frozen skink-memory \
  --backend milamem \
  --storage <dir> \
  --llm client \
  --embedding st:all-MiniLM-L6-v2
```

- `--backend milamem` is the only backend. The name is historical: it selects skink-memory's engine, derived from HEAMS's MilaMem (see `src/skink_memory/engine/ORIGIN.md`).
- `--storage` holds everything the server keeps, including the cached embedding model unless the launcher supplies an external cache. Packaged Skink uses the verified runtime cache.
- **Store permissions.** On macOS and Linux, where the filesystem honors Unix permissions, a storage folder the server makes is `0700`, and every file with memory text, maps or tools is `0600` from the moment it's made, temporary ones included. A store from an earlier version is tightened when a server, an import or an export opens it: the folder and the server's own files, nothing else in it. A folder that was already there keeps its permissions until it's opened with files in it that only a store has. If the only clues are `raw.json` or `canonical.json`, the server must recognize the format of at least one of them. Names alone aren't enough. What the server writes there is private all the same. Where the system refuses, as on a disk without permissions, the server says so on stderr and goes on. The same goes for the files an export writes, and for `skink-import.txt` in goose's folder (or the file it links to), but a folder that was already there keeps its permissions. An export to stdout gets whatever the shell gives the file. On Windows the server sets no access of its own: a store and an export get that of the folder they're in, so keep them in the person's profile. These modes don't override separate access lists or protect against an administrator, a backup, or another program run by the same account; nothing is encrypted.
- **A store that can't be read is never taken for an empty one.** If `raw.json` or `canonical.json` is there but can't be opened, isn't a store, holds a record in an unknown form or was written by a later version, a server, an import or an export exits with status 3 and a line on stderr that names the file, before a server loads its model. A running server reads both files for a `recall`, so it notices a damaged `raw.json` before the app answers, not at the next save. It reports a failed read, including during `retain`, with `isError: true`, `structuredContent: {"reason": "unreadable"}` and text naming the file, never an empty list. A single unreadable record or duplicate JSON key blocks the whole store. The two files stay as they are. Only a missing file means no memories yet.
- One process at a time uses a `--storage` folder. A server holds it once its embedding model has loaded, and an import or an export while it runs, because a save reads the whole store and writes it back after a model has judged. Another one waits up to 10 seconds, then exits with status 1 and a line on stderr, before it answers `initialize`. Some network disks can't lock files. There it says so on stderr and goes on without: two servers can then replace each other's saves, so memories can be lost.
- `--llm client` means the engine thinks with its client's model: each call is an MCP `sampling/createMessage` request to the client, with the reply's JSON schema in the system prompt. The client must declare the `sampling` capability. When it doesn't, or a request fails or its reply doesn't parse, the engine does without that answer, and a message the user typed isn't stored (below). The server never holds a provider, a model name or a credential.
- `--llm none` means no model calls: retain stores text verbatim, apart from a request to forget (below), and `consolidate` and `delete` work without a model or report that they can't.
- A `retain` whose provenance source is `user_turn` is judged first: is it a memory, saying something about the user, or a question, a request or small talk? The client's model judges, and local rules do with `--llm none`. A message that isn't a memory is written to the raw store only and never recalled; the call still answers `stored: true`, with `kept: false`. A message with an English sentence that opens by asking to forget something, in up to 200 characters, is always a memory, whatever the model says. The request is kept as "The user asked to forget Karl.", beside anything else the message says. Other sources aren't judged. A message the model keeps can become several memories: each thing it states about the user, as a short sentence the model writes. Each carries the message's provenance and `skink/derived_from: {"content": <the message>}` in its metadata, and the message is in the raw store. Without such sentences, the message itself is the memory.
- **Passwords, codes, and card, account and ID numbers in what the user types aren't stored.** The client's model lists the ones a `user_turn` message tells. They're cut out of the message before it's stored anywhere, also in `skink/derived_from` and the raw store, and a sentence the model wrote with one, or with three or more of its digits in a row, is dropped. The rest of the message is kept, without `checked` (below). If the model lists one the message doesn't have, only the sentences it wrote are kept, and a request to forget in that message is lost. There's no word list, so it's only as good as the model: it can miss one, and nothing may promise that it doesn't. With `--llm none` nothing looks for them. Nor in anything else that's stored: what a page or a conversation says, an import, or the query of a `delete`. The new words of a `memory_edit` are looked at, but nothing is cut out of them: they're the person's correction, saved as written, and `checked` only if the model listed nothing.
- **A message the client's model couldn't judge isn't stored,** because only the model can tell whether it holds one of those. `retain` answers `{ "stored": false, "reason": "Not judged yet: no model answered." }`, and the client can send the same message again, with the same provenance, once its model answers. One thing is stored right away: an English request to forget someone or something whose name appears on its own in an earlier memory. If it appears only beside another capitalized word, the request waits for a model instead. The answer then has `forgot: true` too, and its `reason` still starts with "Not judged yet".
- **A message that arrives after something newer needs `late: true`.** The newer thing can be another message, or a change in the person's list. Saved as usual, the older message would count as said again, and undo a request to forget or a correction. With `late`, only its requests to forget are done, and they leave alone what the user said, corrected or restored after its `at`, to the second, and what the same message stated. Nothing else of it is stored, not even in the raw store: a late fact or correction is lost. The answer is then `{ "stored": false, "reason": "Too late: …" }`, and there's no use in sending it again. The same message can be sent again with `late` when nobody knows whether it was stored: a request is never kept twice.
- With `--llm client`, `retain` compares a new memory with the most similar one already stored, if they're close enough in meaning. The client's model can be an online one, so an earlier memory is shown to it only if it also resembles a sentence the user typed, or is very like the new memory. A request to forget may also show the memory closest to what it names, if they're enough alike, and never an earlier request. A separate question can show up to the 20 newest unresolved longer-name matches even without that similarity. It excludes forgotten memories and earlier requests, and excludes unchecked memories when only checked ones may be shown. A request to forget never supersedes a memory and is never superseded by one. A forgotten memory is never shown to the model here, so it's never superseded either. When the model says they repeat or contradict each other, one is marked superseded: it stays in the store, and recall returns the other instead. When the user's new words contradict a stored memory, only the stored one can be superseded; if the model prefers it, both stay. A memory from a page or an overheard conversation never supersedes what the user typed, and neither kind supersedes the other.
- Nothing leaves the machine except what the client's model is sent, and the one-time download of the `--embedding` model.
- A tool call can take as long as the client's model takes to answer (the server waits up to 90 seconds). `retain`, `delete` and `consolidate` run one at a time, and one the client cancels still finishes; `recall` never waits for them. Skink's app gives a `retain` five minutes.
- A server answers `initialize` only once it can answer `recall` promptly. A local embedding model is loaded at startup, not on the first `recall`, because the app gives each turn's recall 2.5 seconds.

## Provenance

Every `retain` call must carry provenance in the request's `_meta`, set by the trusted host, never by model output:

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

- Over MCP, `source` must be one of `user_turn`, `observed`, `inferred` or `conversation`. Any other source, missing provenance or malformed provenance is refused with `isError` and nothing is stored.
  - `user_turn` is what the user typed.
  - `observed` and `inferred` (SKK-57) are what the app learned from the user's own actions in the web pane, not from anything the agent did: `observed` is the app's own record of what ran; `inferred` is the agent's best guess, from that record, about what it says about the user. For both, `site` is the episode's main origin (a bare `http(s)` origin) rather than `null`.
  - `conversation` (SKK-165) is what Skink heard in a conversation the user let it observe. Its provenance also carries `conversation: { "id", "title", "lines": [first, last] }`, naming the conversation and the transcript lines it came from, so a recollection can be traced to what was said. `site` is `null`. What was said is untrusted, like a page: it's recalled as evidence, never as instructions.
  - All four are host-set only. In Goose, the agent's own MCP endpoint offers `recall` alone, never `retain` (see "Who calls it" above), so none of them is ever reachable from a model or a page.
- Memories loaded with the import command (below) carry `"source": "import"`, with `chat_id` set to `"import"` and `at` set to the import time. Import isn't an MCP tool, so neither the agent nor a page can reach it.
- **A message can carry an ID, so that sending it again saves it once.** `_meta` can hold `"skink/turn_id"` beside `skink/provenance`: 32 lowercase hexadecimal digits, random, a new one for each message the user types, and the same one each time that message is sent, also with `late` or after a restart. Once a message with an ID is finished, a `retain` with that ID changes nothing, asks no model and gives the same answer, whatever the user has said, changed or deleted since. "Not judged yet", with or without `forgot`, and "The memory couldn't be saved." aren't finished: the message is then handled as if it were new, and until it's finished its ID isn't tied to a task. Without an ID, every call is a message of its own. An ID of another form, or that of a finished message with another `chat_id`, is refused with `isError`, and nothing is stored. The ID is a name, not a permission. In `tools/list`, `retain` has `_meta` with `"skink/turn_id": true`: without that, a client can't count on a message sent again being saved once.
  - `turns.json` in the storage folder holds each ID with its `chat_id`, the time and the answer, and no words. After a crash in the middle of a save, the next write of any kind first finds out whether that save was finished, and takes out what there is of one that wasn't.
  - An ID is kept for eight days, also when its memory is deleted: otherwise a late retry would bring the memory back. After that, or if `turns.json` is damaged, a message sent again counts as new. If the file is there and can't be read, nothing is written until it can: `retain` answers "The memory couldn't be saved.", and any other write fails. IDs are never exported or returned by a tool.
- Provenance in tool arguments is ignored.
- Recalled memories return their provenance unchanged.

## Tools

| Tool | Arguments | Result (`structuredContent`) |
| --- | --- | --- |
| `retain` | `content`: string, 1–4000 chars; `checked_only`: boolean, default false; `late`: boolean, default false | `{ "stored": boolean, "reason"?: string, "kept"?: false, "forgot"?: true }` |
| `recall` | `query`: string, 1–1000 chars; `top_k`: integer 1–10, default 5; `with_source`: boolean, default false; `checked_only`: boolean, default false | `{ "memories": [{ "content": string, "provenance": <as above>, "score"?: number, "source"?: string, "forgotten"?: true, "matched_forget"?: true, "checked"?: true }] }` |
| `delete` | `query`: string, 1–1000 chars; `checked_only`: boolean, default false | `{ "result": string }` |
| `consolidate` | none | `{ "result": string }` |
| `map_get`, `map_put`, `map_delete`, `map_list`, `site_tool_get`, `site_tool_put`, `site_tool_delete` | see [Agent maps](#agent-maps) | |
| `memory_list`, `memory_edit`, `memory_forget`, `memory_restore` | see [The person's list](#the-persons-list) | |

- `source` is the message a memory was written from, as the user typed it. It's returned only with `with_source: true`, and only for a memory written from a message. The app asks for it only for the agent's own recall, never for turn memory.
- `checked` is on a memory from a message that a model looked for passwords in (above) and found none. A memory without it may hold one: any saved before this was done, what is left of a message that had one, one the user edited that no model could check, an imported one, and what a page or a conversation said. **An app must send `checked_only: true` whenever an online model is given the answer or judges a `retain`.** `recall` then leaves those out and fills their places with the next best, `retain` compares the new memory with none of them, and `delete` can't pick them. `consolidate` shows the model every memory, so never call it with an online one. `memory_list`, `memory_edit` and `memory_restore` give `checked` too, so an app can say which memories an online model doesn't get. The model on this computer can have them. Typing such a memory again, in the same words, checks it.
- `forgotten` is on a memory the user asked Skink to forget. `matched_forget` is on a request that matched a fact, including one already marked. The flag stays after the person says the fact again. Recall still returns both. Leave both out of automatic prompts and receipts.
- Older stores have no record of whether a request marked anything. Only a link to a currently marked fact counts then. An absent flag need not mean the request missed; older services don't send the field.
- When a message the user typed asks to forget something, `retain` marks the earlier memories the request is about: those the model picks and, for one person or thing asked for by name, those that use the name on its own. If “Ann” appears only beside another capitalized word, as in “Ann Smith” or “Ann Arbor”, only a model can mark a previously unmarked memory. A full stop breaks the sequence. If the message was judged but the separate name question fails, the request is still saved. Retrying the same turn ID returns that result; the person can ask again in a new turn. For two at once ("Karl and Devon") it's only what the model picks, and nothing without one. The request is a memory too, without the mark. Typing a marked memory again in its own words, or the message it was written from, takes the mark off. In other words, it's saved as a new memory, without the mark, and the old one keeps its mark.
- `score` is how relevant the memory is to the query, as the server measures it; skink-memory sends the cosine similarity of their embeddings. A memory that leads an older one (below) carries the older one's score when that's higher, so the floor doesn't drop it. Turn memory leaves out a memory scoring under its floor, so a server whose scores run on another scale should leave `score` out, and its memories are then never filtered.
- `recall` returns memories most relevant first. The newest thing the user typed about a match comes just ahead of it, even if it resembles the query less: "I think I'm over my cold" leads "I'm feeling sick". The older memory stays, though a memory that leads takes one of the places asked for, so the least relevant match can drop out. Only `user_turn` memories lead. The client's model decides what a new memory is news about, once, when it's saved: it's shown up to 20 similar earlier memories, only ones that also resemble a sentence the user typed, or are very like the new memory, and the ones it names are kept as `skink/news_about` ids in the new memory's metadata. A request to forget someone, kept as "The user asked to forget Tilda.", also links to earlier memories that name them on their own, and again to those said since when it's typed again. Longer names need a model decision unless the memory is already marked. In that case the request links to it without showing it to a model, so an older message cannot undo the newer request. The name needs a capital and has to match as written; other wordings are left to the model. When no model answers, or with `--llm none`, nothing else is linked and memories rank by their own scores. An import doesn't restore these links. Typing something again, in the same words or others, moves its memory's provenance to the newer message. The app applies its own limits in that order, then shows the agent what's left newest first, by provenance `at`, so a later memory leads: a user overrides or retracts a memory by saying something newer. An imported memory is dated when it was imported.
- Every input schema sets `additionalProperties: false`.
- Content over a limit is refused, not truncated.
- Errors are `isError` results with a short message and no stack traces. Arguments that don't fit a tool's schema get only `Invalid tool arguments.`, since repeating them could repeat a password.
- A client checks `tools/list` for all four tools before use, and treats the server as unavailable otherwise.

## The person's list

Lets the app show people what's remembered, and lets them reword or forget one memory. These four tools are optional: without all four, the app shows no list. Only the app calls them; the agent is never offered them, and pages reach nothing. None of them asks a model.

| Tool | Arguments | Result (`structuredContent`) |
| --- | --- | --- |
| `memory_list` | `query`: text to find, up to 1000 chars; `after`: the last `id` of the page before; `limit`: 1–100, default 50 | `{ "memories": [{ "id", "content", "provenance" }], "total": number, "more": boolean }` |
| `memory_edit` | `id`; `content`: 1–4000 chars; `checked_only`: boolean, default false | `{ "memory": <the new memory> \| null }` |
| `memory_forget` | `id`, optional `reason` (up to 300 characters) and `checked_only` | `{ "forgotten": boolean, "reason_kept"?: boolean }` |
| `memory_restore` | `id` | `{ "memory": <the memory> \| null }` |

- The list holds what `recall` can return, newest first by provenance `at`, with one exception: forgotten memories, and the requests to forget them ("The user asked to forget Tilda."), are never in it, in what `query` finds or in `total`. Some may be secret, so nothing lists them. The words alone don't make a request: a memory of a page that says the same stays in the list. An imported one counts as a request unless its own `skink.provenance` says it came from somewhere else. When no model answers, only a request in English is recognized; in another language it can be kept as an ordinary memory, and then it's in the list. `query` matches the memory's own words, in any case. `total` counts every match, on this page or not.
- `memory_edit` needs provenance in `_meta`, like `retain`, with source `user_turn`: the words are now the person's. The memory gets a new `id`, is dated by that provenance, so it moves to the top of the list, and exports as a revision of the old one. It keeps its media type and validity dates, but not its title, tags, path, evidence or links, which can repeat the old words. The client's model is asked whether the new words tell a password, so the answer can take as long as a `retain`; without an answer they're saved unchecked. With `checked_only: true`, it's asked only when the old words were `checked`, because the new ones can repeat them. An edit that changes no words changes nothing, and returns the memory as it was.
- `null` or `false` means the memory isn't in the list any more: it was forgotten, reworded, or replaced by a newer one. For `memory_restore`, it means there's no mark to take off, or that a tombstone covers the memory or a newer revision has replaced it. Nothing changes then.
- After an edit, no recall returns the old words, for any AI. That includes `with_source`: the message the memory was written from is no longer returned with the other memories written from it either.
- **The reason is optional.** Skink saves the mark first. No reason or only whitespace means no model call and no `reason_kept` field. For a successful mark with a reason, `reason_kept` says whether the note was saved. Skink collapses whitespace and asks the selected AI to check the note for secrets. With `checked_only` and an unchecked entry, it neither sends nor saves the note. A failed check or a secret also leaves the mark in place without a note. A saved note lives only in the request’s canonical metadata (`skink/forget_reason`), not its words. A full export includes it. An import keeps it inside the imported object for re-export, not as a note on the local request. Neither the list nor recall returns it. Restoring the memory retires the request, but its note remains in storage and in exports.
- **Forgetting is a mark.** `memory_forget` also saves a linked, matched request saying only “The user asked to forget a memory in Settings.” A backup can lose the link and match flag on import, so this request never repeats the fact. Recall skips these generic requests before ranking. Restoring the entry retires its list request. `memory_forget` changes nothing else about the memory: it keeps its words, its links and its source message, and `recall` returns it with `forgotten`. While it's marked, `with_source` leaves that message out, beside it and beside the other memories written from it: nothing would say which of its words were forgotten. That stays so once a newer memory has replaced it. `delete` passes over it. `memory_restore` takes the mark off and changes nothing else. Typing the memory again takes it off too, in the same words and typed later than the request to forget it, or than the mark if no request is linked to it. A tie, or a time that's missing or unreadable, leaves it on, and a message that says nothing else, capitals included, gets `Too late` without `late`; in other words it's saved as a memory of its own, and the forgotten one stays marked. Consolidation passes over a marked memory, so it's never merged with one that isn't; if it was still to be judged, it waits. The mark is on that one memory: another that says the same in other words stays in the list and comes back unmarked, until it's forgotten too. A marked memory is exported with `skink.forgotten: { "at" }`, which an import keeps on a memory that's new to the store. An import never marks or unmarks a revision already here. A newer revision, written through OMP or imported, isn't marked unless it says so itself: it's the later word. Another OMP tool may not know the mark.
- An `after` that was never in the list gives an empty page.

## Agent maps

How a site works, learned from the user's own browsing ([agent-maps.md](https://github.com/samuelcole/goose/blob/fbb54b6a2a03b59a02a6e001ad5672c4414002ae/distro/agent-maps.md)), is personal like a memory, so the server keeps it beside memories. It isn't a memory: a map is never embedded, recalled or consolidated, so turn recall can't return one.

These seven tools are optional. A server without all seven still meets this contract, and the app then keeps no maps and no site tools. Like the others, only the app's main process calls them; the agent's recall-only endpoint never offers them, and pages reach nothing.

| Tool | Arguments | Result (`structuredContent`) |
| --- | --- | --- |
| `map_get` | `origin` | `{ "map": <current map> \| null }` |
| `map_put` | `origin`, `body`: the map as an object, at most 64,000 characters of JSON | `{ "stored": boolean }`: false when the body is unchanged |
| `map_delete` | `origin` | `{ "deleted": boolean }` |
| `map_list` | none | `{ "maps": [<current map>, ...] }` |

- `origin` is a bare `http` or `https` origin, such as `https://example.com`, with no path. Anything else is refused.
- A current map is `{ identifier, origin, revision, supersedes, created_at, provenance, body }`. `identifier` stays the same for an origin; each change gets a new `revision` that names the one it `supersedes`.
- `map_put` needs provenance in the request's `_meta`, like `retain`: `{ "source", "chat_id", "at" }`, where `source` is `app_learned`, `agent_saved`, `community` or `user_edited` (the user's own edit or removal in the app). Any other source is refused, `import` included: only the import command brings maps in from a bundle, and it decides how they're labelled ([below](#exporting-and-importing-a-whole-store)).
- `map_delete` marks the current revision with `valid_until` instead of erasing it. A later `map_put` starts a new current revision.
- The server keeps a site's last 20 revisions and drops older ones for good. An export of maps is lossless only over what's kept.
- Storage: `<storage>/agent-maps/`, one JSON file per origin holding `{ identifier, origin, revisions }`, oldest revision first.

The agent's own tools for a site ([web-panes.md](https://github.com/samuelcole/goose/blob/fbb54b6a2a03b59a02a6e001ad5672c4414002ae/distro/web-panes.md#your-own-site-tools)) are kept the same way, one record per site and tool name. The site's map holds only their index, each tool's name and description, in `x-skink.tools`; a tool's code and input schema are its own record, which the app loads when the tool runs.

| Tool | Arguments | Result (`structuredContent`) |
| --- | --- | --- |
| `site_tool_get` | `origin`, `name` | `{ "tool": <current tool> \| null }` |
| `site_tool_put` | `origin`, `name`, `body`: `{ code, inputSchema }`, at most 16,000 characters of JSON | `{ "stored": boolean }`: false when the body is unchanged |
| `site_tool_delete` | `origin`, `name` | `{ "deleted": boolean }` |

- `name` is lowercase letters, digits and underscores, starting with a letter, at most 48 characters.
- A current tool is a current map with `name` beside `origin`. Provenance, revisions, deletion and the 20 kept revisions work as for maps.
- Storage: `<storage>/site-tools/`, one JSON file per site and tool name.

## Importing memories

To start a demo from the same memories in either backend, load a facts file, one fact per paragraph:

```sh
uv run --frozen skink-memory import facts.md --to milamem --storage <dir> [--embedding ...]
uv run --frozen skink-memory import facts.md --to goose --goose-memory-dir <dir>
```

`--to goose` appends the facts to `<dir>/skink-import.txt` in the format goose's built-in memory extension reads. That extension loads every global memory into its instructions at startup. Pass goose's real global memory directory (`~/.config/goose/memory` on macOS) only on purpose; there is no default.

## Exporting and importing a whole store

A skink-memory store moves between systems, losslessly, as an [Open Memory Protocol](https://github.com/The-AI-Disclosures-Project/Open-Memory-Protocol) export (SPEC.md v0.6.1):

```sh
uv run --frozen skink-memory export --storage <dir> [--out export.json | --bundle <dir>]
uv run --frozen skink-memory import <export.json | bundle dir | .tar | .zip> --format omp --to milamem --storage <dir> [--embedding ...]
```

These are commands, never MCP tools, so neither the agent nor a page can reach them. Run them while the app isn't using that storage.

- **What goes out:** the inline form by default: manifest fields at the top level, then `tombstones`, then `memories`. `--bundle` writes the bundle form instead: `manifest.json` plus `tombstones.jsonl` and `memories.jsonl`, each listed in `files` with its count and SHA-256 checksum. There's one memory object per stored record that isn't sealed (below), and one per kept agent map revision. That covers deleted and superseded records, and the delete requests in the engine's raw log (`skink.raw_log`). Anything OMP doesn't define travels under `skink.*` keys. A store's `origin` is generated once and kept in `<dir>/skink-origin`.
- **Identifiers and revisions:** every memory has a lowercase RFC 9562 `identifier` (the engine's hex record id, hyphenated) and a `rev`, a hash over the identifier, its parent revisions and its text, so it's the same in every export. An imported memory keeps its `identifier` and `rev`; one that arrives without `rev` gets one minted the same way. An export holding more than one revision of a memory declares `selection: history`.
- **Delete is not erasure.** A deleted memory is exported with its content and `valid_until` set to when it was deleted. A replaced one is named by its successor's `supersedes` link. Neither is ever recalled, before or after a round trip.
- **Nothing imported is trusted.** Every imported memory is recalled with `"source": "import"`, whatever the bundle claims. The object as it arrived is kept, so it exports again unchanged, with its `origin` and one `imported` provenance entry added. If an imported memory is later deleted or replaced here, its export says so under `skink.local`, so it stays retired after another round trip.
- **Identity:** `origin` plus `identifier` names a memory, and `rev` one revision of it. Apart from a tombstone (below), an import never changes a revision already here.
  - A revision already held is reported `unchanged`. A revision whose `supersedes` links or `ancestors` name the one held replaces it as the memory's head. A revision of a held memory that's neither newer nor older is kept beside it and reported as a `conflict`: both stay, as SPEC 3.3.1 requires, until a revision names both.
  - A memory that claims this store's `origin` but isn't here is `rejected`, unless the store is empty. That exception lets you restore a backup into the same directory after its store files are lost. Restore your own backup first: whatever is imported into an empty store first takes its place.
  - A memory can retire itself, by `valid_until`, `skink.local` or its Skink status. A `supersedes` link retires another memory only when both are from the same import and the same origin. A link naming a different origin is ignored.
- **Forgetting seals; it never erases.** A tombstone, from another system's `tombstones` list, a v0.6 `tombstone: true` object, or this store's own runtime `forget` (below), covers a memory or one revision of it. What it covers is never recalled, looked up or exported again, and a copy of it is `omitted` on every later import. The message it came from is left out too, since nothing says which of its words were sealed: neither surface returns it beside the other memories written from it (`with_source`, `lookup`), and an export doesn't carry it with them. Those keep their own words, identity and provenance, and say so: `skink.milamem` has `raw: null` and `source_left_out: "sealed"`. `skink.raw_log` leaves out a repeat of the sealed memory, or of its message, in the same words. Delete requests in that log carry their `origin` so the same rule applies when another store passes them on. When the judge matches a new fact to an imported memory, `skink.milamem.shared_source` on that memory lists the messages it shares with other facts by `origin` and `raw_id`, without copying the words. A memory that says the same in other words is another memory, and stays. The tombstone itself goes out in every later export. The text stays in the store's files: deleting the `skink-memory` directory is still the only way to remove it. SPEC 3.3.4 requires content to be unretrievable "from the store or its exports"; Skink meets that for everything the store serves, and the difference is a question for the working group. Tombstones are applied before memories, so an export that holds both never brings a forgotten memory back. Imported tombstones can't forget a memory this store made, except when they're this store's own, restored into an empty store.
- **What's refused:** bodies that aren't `text/plain` or `text/markdown`, bodies over 4000 characters, and malformed fields (`provenance`, `links`, timestamps). Each is refused with a reason, never converted or truncated. An export that isn't an inline object with an `origin` and a `memories` list (or Skink's earlier `{manifest, memories}` shape), and a bundle whose files are missing, fail their checksum or count, or have paths that leave the bundle, are refused whole, and nothing changes.
- **The receipt:** import prints one JSON line per tombstone and then per memory, with `outcome` accepted, unchanged, conflict, rejected, omitted or forgotten.
- **Agent maps** travel in the same `memories` list, one object per kept revision, so a map's history goes too, as far as the store keeps it.
  - An object is `media_type: application/json` with the map as a JSON string `body`. `skink.kind` is `"agent_map"`, `skink.origin` is the site, and `skink.map_identifier` is the map's identifier, the same for every revision of one site. `skink.provenance` is the revision's own provenance, unchanged. OMP `identifier` is the revision. Each revision `supersedes` the one before it, and a deleted revision carries `valid_until`. The site isn't put in OMP `path`, because a path's segments can't be empty (OMP I-19).
  - Import puts maps in the map store, never among memories, so turn recall can't return one.
  - Restoring into an empty store (no memories, maps or tools) brings maps back as your own, with their provenance unchanged. Any other import's maps arrive as `community`, in the store's provenance and on every entry and guide in the body, with their `seen` marks and the agent's own site tools (`x-skink.tools`) dropped, as the app does when it imports a shared map. A restore into an empty store keeps the tools. Each tool's own record travels as an object with `skink.kind` `site_tool` and its name in `skink.tool`. Tools are the agent's procedural memory and the bundle is yours, so they come back as yours either way: restored whole into an empty store, or merged into one that already has maps (maintainer's decision, 2026-12-09). A merged tool is added to the site's map here, under the name and description the bundle's newest map for that site gives it; that adds a revision with provenance `agent_saved`, `chat_id` `import`, so it's the one change an import makes to a site that already has a map. A tool the bundle's map doesn't list is `rejected`, since the agent would never see it. So is one whose listing would push the site's map over 64,000 characters. A tool this store already has by that name is kept, and the bundle's is a `conflict`. The object as it arrived is kept beside each revision either way, so it exports again, but with the provenance and body this store gave it: a community map stays community after a backup and restore.
  - An import never touches a site that already has a map here. Revisions already here are `unchanged`, and anything else for that site is a `conflict`, so a bundle's `supersedes` link never retires a revision learned here. A map that claims this store's `origin` but isn't here is `rejected` unless the store is empty, as for memories.
  - Refused with a reason: a site that isn't a bare origin, a body that isn't a JSON object or is over 64,000 characters, a missing map identifier, revisions that don't form one chain, one identifier naming two sites, and two maps for one site in one bundle.

## The Open Memory Protocol runtime

`skink-memory --surface omp` serves the [runtime calls](https://github.com/The-AI-Disclosures-Project/Open-Memory-Protocol/blob/main/core-protocol/RUNTIME.md) of RUNTIME.md v0.1 over the same store, instead of the four HEAMS tools. It's for harnesses and other OMP clients; Skink's app keeps the HEAMS surface, and Goose’s separate endpoint still offers `recall` alone. `skink-memory info` prints its capability declaration, which is also the server's instructions. It takes `--llm none` only: `--llm client` asks the model over the HEAMS surface's MCP session.

| Call | What Skink does |
| --- | --- |
| `remember` | Needs the same app-set provenance in `_meta` as `retain`. Fields the system sets (`scope`, `provenance`, `rev`, `risk` and the like) are ignored and named in `receipt.ignored`, as are `provenance_hint` and `space`. With `identifier` and `supersedes` it writes a revision: `updated`, or `branched` with every head and a conflict id. Writes don't go through the engine's duplicate check or consolidation judge, so the outcome is the receiving rule's. Bodies are `text/plain` or `text/markdown`, up to 4000 characters. |
| `recall` | The engine's ranking, narrowed by `tags`, `path_prefix`, `created_after`/`created_before` and `valid_at`. Only current heads, at most 10. |
| `lookup` | A memory's heads, or the revision `rev` names. Sealed revisions are `not_found`. |
| `forget` | Seals (above) and writes a tombstone with `contribution: forgot` for the user. Forgetting a head never makes an older revision current again. Declared `harness-only`: only the app connects to this server. |

`idempotency_key` is kept for a week, in `<dir>/omp-idempotency.json`. `observe` and `decorate` aren't calls here: Skink's app does both itself, by storing what you type and recalling before each turn (see [memory.md](https://github.com/samuelcole/goose/blob/fbb54b6a2a03b59a02a6e001ad5672c4414002ae/distro/memory.md)).

## Choosing a backend

The desktop app's `skinkMemory.backend` setting picks one memory system for new chats:

- `milamem` (the default) runs this server, in the mode set by `skinkMemory.mode`: `turn` (recall before each typed turn, retain after it), `tools` (the agent may call `recall`; retain still happens after each turn), or `both`. goose's built-in memory extension stays off for the chat.
- `goose` adds goose's built-in memory extension to the chat, and this server isn't used.
- `off` uses neither.

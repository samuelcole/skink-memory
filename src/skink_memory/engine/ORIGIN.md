# Where this engine came from

skink-memory's engine is derived from MilaMem, the memory system in [HEAMS](https://github.com/milatechtransfer/heams) (Holistic Evaluation of Agent Memory Systems, [paper](https://arxiv.org/abs/2611.20144)), by Mila - Quebec AI Institute. HEAMS is licensed under the Apache License 2.0; its [LICENSE](LICENSE) and [NOTICE](NOTICE) are kept here.

It was copied from HEAMS commit `c09771f7978646e90580d974e90d92574eeba66e`:

| Here | In HEAMS |
| --- | --- |
| `skink_memory/engine/` | `memory_plugins/heams_memory_milamem/src/heams_memory_milamem/` |
| `skink_memory/engine/heams_api/` | `python_package/src/heams/memory_systems/`: `api.py`, `base.py`, `plugins.py`, `schemas.py`, `shared_types.py` and `usage.py` |
| `tests/engine/` | `memory_plugins/heams_memory_milamem/tests/` |

## What changed in the copy

- Import paths: `heams_memory_milamem` became `skink_memory.engine`, and `heams.memory_systems` became `skink_memory.engine.heams_api`. The engine no longer imports `heams`, so the rest of HEAMS, its benchmark harness, isn't installed with Skink.
- The package docstring in `__init__.py`.
- `heams_api/__init__.py` is new and empty: HEAMS's own imports modules that weren't copied. The engine imports from `heams_api.api` and the other modules directly.
- `tests/test_factory.py` was left out: it tests HEAMS's plugin loader and benchmark configs, which aren't part of skink-memory.

## Changed since

- `heams_api/plugins.py` and `plugin.py`: HEAMS's plugin catalog and loader were removed. The loader found plugins by entry point and listed two built-in systems that were never copied, so it couldn't run here, and nothing else used the catalog. `plugin.py`, which described the engine as a HEAMS plugin, went with them: skink-memory builds its engine directly (`skink_memory/backends.py`). The plugin descriptors stay. HEAMS's own loader still finds skink-memory through the entry point in `pyproject.toml`.
- `model_calls.py`: a call for model `client` goes to a completer the server installs, which asks the app's model over MCP sampling (`skink_memory/sampling.py`). The reply's JSON schema goes in the system prompt, and the reply is checked with the engine's own models, since the app's model has no structured output.
- `design/canonical_helpers.py`: a memory learned from a web page (`observed`, `inferred`) or overheard in a conversation (`conversation`) only supersedes one of the same kind, in retain and in consolidation.
- `design/retain/lifecycle.py`: when the retain judge says an older memory wins a conflict against what the user just typed, both stay. During retain, a message's facts never displace each other: one that repeats a stored memory, or is folded into it, stays when another fact of the message replaces that memory. Repeating what a page or a conversation said stores it as the user's.

- `keep.py` and `design/retain/lifecycle.py`: with `keep_judge` on, a message the user typed (provenance source `user_turn`) is judged before it becomes a memory, by the model or by local rules. One that says nothing about the user goes to the raw store only. It's off by default, as in MilaMem; Skink's server turns it on. When the model keeps a message, the facts it writes are projected instead of the message, one canonical record each (`canonical:<raw id>` for the first, `canonical:<raw id>:<n>` after), all with the same `raw_source_id`; each goes through the duplicate check and the retain judge on its own.

Other changes after the copy are in this repo's history. MilaMem at the commit above stays a development dependency, so `tests/test_engine_fork.py` can check that a store either one writes recalls the same in the other.

- `keep.py`, `milamem.py`, `design/retain/lifecycle.py`: only newly marked `observed` visits skip the model comparison and use an exact per-site repeat check. Online recall can separately opt in to these visits without calling them checked. `milamem.py` and `recall_strategies.py` let the server empty the embedding cache when history is cleared: its keys contain memory text.

Skink makes changes here from real use, and offers what it learns back to the HEAMS team as feedback, with evidence.

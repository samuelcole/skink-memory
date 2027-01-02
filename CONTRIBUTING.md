# Contributing

Bug reports, questions and pull requests are welcome on GitHub. For a new tool, or a change to what one does, please open an issue first: other programs depend on [the contract](CONTRACT.md).

## Set up and test

```sh
uv sync --frozen --python ">=3.12.6,<3.13"
uv run --no-sync python -m pytest -q tests/test_examples_memory.py
uv run --no-sync python -m pytest -q
```

The first test file uses the example the way a person would, and takes a minute or two. The whole suite can take more than half an hour. Both use a real server and a real embedding model, which the first run downloads. Neither needs an API key.

### The agent's calls

`tests/test_agent_calls.py` replays the calls that Skink's agent makes to this service, from a recording in `tests/fixtures/memory_calls.json`. It loads no model and takes under a minute. The recording is a copy from [skink-agent](https://github.com/samuelcole/skink-agent), whose own tests write it, so don't edit it here. `tests/fixtures/memory_calls.commit` names the commit it came from. To copy a newer one, with a skink-agent checkout beside this one:

```sh
git -C ../skink-agent fetch origin
commit=$(git -C ../skink-agent rev-parse origin/main)
git -C ../skink-agent show "${commit}:tests/fixtures/memory_calls.json" > tests/fixtures/memory_calls.json
echo "$commit" > tests/fixtures/memory_calls.commit
uv run --no-sync python -m pytest -q tests/test_agent_calls.py
```

A new case needs a test of its own, and the test file fails until it has one. If a check fails, first find out which of the two changed, and whether that was meant.

## Pull requests

- Start with a test that fails without your change. The tests in `tests/` start a real server; `tests/conftest.py` shows how.
- If a tool's behavior changes, change `CONTRACT.md` in the same pull request.
- Use made-up people and facts. Never put real memories, stores, exports or keys in the repository.
- Engine code from MilaMem is in `src/skink_memory/engine/`. Note what you change there in its [`ORIGIN.md`](src/skink_memory/engine/ORIGIN.md), and keep its license and notice.

The project is under the [Apache License 2.0](LICENSE), and so are contributions to it.

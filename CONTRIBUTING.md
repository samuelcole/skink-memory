# Contributing

Bug reports, questions and pull requests are welcome on GitHub. For a new tool, or a change to what one does, please open an issue first: other programs depend on [the contract](CONTRACT.md).

## Set up and test

```sh
uv sync --frozen --managed-python --python 3.12
uv run --no-sync python -m pytest -q tests/test_examples_memory.py
uv run --no-sync python -m pytest -q
```

The first test file uses the example the way a person would, and takes a minute or two. The whole suite can take more than half an hour. Both use a real server and a real embedding model, which the first run downloads. Neither needs an API key.

## Pull requests

- Start with a test that fails without your change. The tests in `tests/` start a real server; `tests/conftest.py` shows how.
- If a tool's behavior changes, change `CONTRACT.md` in the same pull request.
- Use made-up people and facts. Never put real memories, stores, exports or keys in the repository.
- Engine code from MilaMem is in `src/skink_memory/engine/`. Note what you change there in its [`ORIGIN.md`](src/skink_memory/engine/ORIGIN.md), and keep its license and notice.

The project is under the [Apache License 2.0](LICENSE), and so are contributions to it.

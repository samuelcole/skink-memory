"""Two processes on one storage folder would replace each other's saves."""

from __future__ import annotations

import errno
import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager

import pytest
from conftest import SERVER_COMMAND, mcp_client

from skink_memory import cli
from skink_memory.backends import DEFAULT_EMBEDDING, build_memory_system
from skink_memory.one_writer import StorageInUse, only_writer


def _serve(storage) -> subprocess.CompletedProcess:
    return subprocess.run(
        [SERVER_COMMAND, "--storage", str(storage), "--llm", "none"],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120,
    )


def test_one_at_a_time(tmp_path):
    with only_writer(tmp_path):
        with pytest.raises(StorageInUse), only_writer(tmp_path, wait=0.2):
            pass
        with only_writer(tmp_path / "another", wait=0):
            pass
    with only_writer(tmp_path, wait=0):
        pass


def test_a_disk_that_cannot_lock_files(tmp_path, monkeypatch, capsys):
    def refuse(*_):
        raise OSError(errno.ENOLCK, "No locks available")

    module, name = ("msvcrt", "locking") if os.name == "nt" else ("fcntl", "flock")
    monkeypatch.setattr(f"{module}.{name}", refuse)
    with only_writer(tmp_path, wait=0):
        pass
    assert "can't be locked" in capsys.readouterr().err


@pytest.mark.asyncio
async def test_a_second_server_ends_and_a_later_one_starts(tmp_path):
    async with mcp_client(backend="milamem", storage=tmp_path) as session:
        assert (await session.list_tools()).tools
        second = _serve(tmp_path)
        assert second.returncode == 1 and not second.stdout, second
        assert second.stderr.strip().endswith("another process is using this memory storage"), second.stderr
        facts = tmp_path / "facts.md"
        facts.write_text("- The user has a cat.\n")
        added = subprocess.run(
            [SERVER_COMMAND, "import", str(facts), "--to", "milamem", "--storage", str(tmp_path)],
            capture_output=True, text=True, timeout=120,
        )
        assert added.returncode == 1 and "another process" in added.stderr, added
        exported = subprocess.run(
            [SERVER_COMMAND, "export", "--storage", str(tmp_path)], capture_output=True, text=True, timeout=120
        )
        assert exported.returncode == 1 and not exported.stdout, exported
        assert (await session.list_tools()).tools
    assert _serve(tmp_path).returncode == 0


def test_a_server_that_was_killed_leaves_nothing_behind(tmp_path):
    held = subprocess.Popen(
        [SERVER_COMMAND, "--storage", str(tmp_path), "--llm", "none"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    )
    held.stdin.write('{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"t","version":"1"}}}\n')
    held.stdin.flush()
    assert held.stdout.readline()
    with pytest.raises(StorageInUse), only_writer(tmp_path, wait=0):
        pass
    held.kill()
    held.wait()
    with only_writer(tmp_path, wait=2):
        pass


def test_a_server_still_loading_its_model_holds_nothing(tmp_path, monkeypatch):
    def load(*_, **__):
        with only_writer(tmp_path, wait=0):  # as another server would
            raise KeyboardInterrupt

    monkeypatch.setattr(cli, "load_model", load)
    with pytest.raises(KeyboardInterrupt):
        cli.main(["--storage", str(tmp_path), "--llm", "none"])


def test_an_export_from_a_folder_that_is_not_there(tmp_path, capsys):
    missing = tmp_path / "missing"
    with pytest.raises(SystemExit) as refused:
        cli.main(["export", "--storage", str(missing)])
    assert refused.value.code == 2 and "no memory storage" in capsys.readouterr().err
    assert not missing.exists()


@pytest.mark.parametrize("llm", ["none", "client"])
def test_a_server_that_waited_starts_from_what_the_last_one_left(tmp_path, monkeypatch, llm):
    def say(memory, content, day, source="user_turn"):
        provenance = {"source": source, "chat_id": "a", "at": f"2026-01-0{day}T00:00:00Z", "site": None, "fragment": None}
        memory.retain(content, metadata={"skink/provenance": provenance})
        memory.recall(query=content, top_k=5)

    def vectors():
        return json.loads(next(tmp_path.rglob("*embedding*.json")).read_text()).keys()

    built = []
    monkeypatch.setattr(cli, "build_memory_system", lambda *a, **k: built.append(1) or build_memory_system(*a, **k))
    first = build_memory_system("milamem", storage_dir=tmp_path, llm="none", embedding=DEFAULT_EMBEDDING)
    say(first, "I have a cat.", 1)
    kept = set()

    @contextmanager
    def wait(storage):
        # The second has loaded its model, and read nothing yet. The first
        # saves once more, and ends.
        assert not built
        say(first, "I have a dog.", 2)
        kept.update(vectors())
        with only_writer(storage, wait=0):
            yield

    async def serve(memory, _maps):
        # Not typed, so it's stored though no model answers here.
        say(memory, "I have a boat.", 3, source="conversation")
        found = str(memory.recall(query="What do I have?", top_k=5))
        assert all(f"I have a {thing}." in found for thing in ("cat", "dog", "boat")), found

    monkeypatch.setattr(cli, "only_writer", wait)
    monkeypatch.setattr(cli, "serve_stdio", serve)
    cli.main(["--storage", str(tmp_path), "--llm", llm])
    assert kept and kept < set(vectors())


# Starts a server, saves something, and never says what its model thinks of it.
APP = """
import json, subprocess, sys, time
server = subprocess.Popen(sys.argv[1:], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
def send(**message):
    server.stdin.write(json.dumps({"jsonrpc": "2.0", **message}) + "\\n")
    server.stdin.flush()
send(id=1, method="initialize", params={"protocolVersion": "2025-06-18", "capabilities": {"sampling": {}},
                                        "clientInfo": {"name": "app", "version": "1"}})
server.stdout.readline()
send(method="notifications/initialized")
provenance = {"source": "user_turn", "chat_id": "a", "at": "2026-01-01T00:00:00Z", "site": None, "fragment": None}
send(id=2, method="tools/call", params={"name": "retain", "arguments": {"content": "I have a cat."},
                                        "_meta": {"skink/provenance": provenance}})
while "sampling/createMessage" not in server.stdout.readline():
    pass
print("judging", flush=True)
time.sleep(600)
"""


def test_an_app_killed_during_a_save_does_not_keep_the_next_one_waiting(tmp_path):
    command = [SERVER_COMMAND, "--storage", str(tmp_path), "--llm", "client"]
    with subprocess.Popen([sys.executable, "-c", APP, *command], stdout=subprocess.PIPE, text=True) as app:
        assert app.stdout.readline() == "judging\n"
        with pytest.raises(StorageInUse), only_writer(tmp_path, wait=0):
            pass
        app.kill()
        began = time.monotonic()
        with only_writer(tmp_path, wait=120):
            took = time.monotonic() - began
    assert took < 5

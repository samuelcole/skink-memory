"""Two processes on one storage folder would replace each other's saves."""

from __future__ import annotations

import errno
import os
import subprocess

import pytest
from conftest import SERVER_COMMAND, mcp_client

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

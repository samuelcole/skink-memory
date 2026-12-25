"""examples/memory/memory.py, run as a person runs it: typed lines in, printed
lines out, against a real server. Everyone here is made up."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLE = Path(__file__).parent.parent / "examples" / "memory" / "memory.py"
SKINK_MEMORY = Path(sys.executable).parent / "skink-memory"


def _type(storage: Path, *lines: str) -> list[str]:
    """What the example printed for each line."""
    done = subprocess.run(
        [sys.executable, EXAMPLE, "--storage", storage],
        input="\n".join([*lines, "quit"]) + "\n",
        capture_output=True,
        text=True,
        timeout=120,
        env=os.environ,
    )
    assert done.returncode == 0, done.stderr
    return [answer.strip() for answer in done.stdout.split("> ")[1:-1]]


@pytest.mark.semantic
def test_the_readme_session_a_restart_and_a_copy(tmp_path):
    store, copy, export = tmp_path / "store", tmp_path / "copy", tmp_path / "export.json"
    assert _type(
        store,
        "remember I prefer taking the train.",
        "remember I live in Lisbon.",
        "recall Where do I live?",
        "list",
        "edit 1 I live in Porto.",
        "forget 2",
        "list",
        "recall How do I like to travel?",
    ) == [
        "Remembered.",
        "Remembered.",
        "I live in Lisbon.",
        "1. I live in Lisbon.\n2. I prefer taking the train.",
        "Updated.",
        "Marked as forgotten.",
        "1. I live in Porto.",
        "I live in Porto.\n(Left out, marked as forgotten: 1)",
    ]

    subprocess.run([SKINK_MEMORY, "export", "--storage", store, "--out", export], check=True)
    # The mark goes with the export, and so do the forgotten words.
    assert "I prefer taking the train." in export.read_text()
    subprocess.run(
        [SKINK_MEMORY, "import", export, "--format", "omp", "--to", "milamem", "--storage", copy], check=True
    )
    after = ["1. I live in Porto.", "I live in Porto.\n(Left out, marked as forgotten: 1)"]
    for storage in (store, copy):
        assert _type(storage, "list", "recall How do I like to travel?") == after


def test_restore_after_the_numbers_have_moved(tmp_path):
    assert _type(
        tmp_path,
        "restore",
        "forget 1",
        "remember I have a dog.",
        "remember I like tea.",
        "remember I play the cello.",
        "list",
        "forget 2",
        "list",
        "restore",
        "list",
        "remember What time is it?",
        "remember My dog is called Biscuit.",
        "remember Forget what I said about Biscuit.",
        "recall What is Biscuit?",
    ) == [
        "Nothing has been forgotten since you started.",
        "Use a number from the last `list`.",
        "Remembered.",
        "Remembered.",
        "Remembered.",
        "1. I play the cello.\n2. I like tea.\n3. I have a dog.",
        "Marked as forgotten.",
        "1. I play the cello.\n2. I have a dog.",
        "Restored.",
        "1. I play the cello.\n2. I like tea.\n3. I have a dog.",
        "Not kept: that doesn't say anything about you.",
        "Remembered.",
        "Remembered.",
        "I have a dog.\n(Left out, marked as forgotten: 1)",
    ]

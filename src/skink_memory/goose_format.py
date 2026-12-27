"""Appends facts to goose's text-based memory file format.

Matches `crates/goose-mcp/src/memory/mod.rs`'s `remember`: an optional
`# tags` line, then the text, then a blank line.
"""

from __future__ import annotations

from pathlib import Path

from skink_memory.private_files import append_private

GOOSE_IMPORT_FILENAME = "skink-import.txt"


def append_goose_memory(goose_memory_dir: Path, fact: str) -> None:
    path = goose_memory_dir / GOOSE_IMPORT_FILENAME
    append_private(path, f"{fact}\n\n")

"""Appends facts to goose's text-based memory file format.

Matches `crates/goose-mcp/src/memory/mod.rs`'s `remember`: an optional
`# tags` line, then the text, then a blank line.
"""

from __future__ import annotations

from pathlib import Path

GOOSE_IMPORT_FILENAME = "skink-import.txt"


def append_goose_memory(goose_memory_dir: Path, fact: str) -> None:
    goose_memory_dir.mkdir(parents=True, exist_ok=True)
    path = goose_memory_dir / GOOSE_IMPORT_FILENAME
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"{fact}\n\n")

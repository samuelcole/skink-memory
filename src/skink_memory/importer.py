"""`skink-memory import`: loads a facts file, one fact per paragraph, into
either backend. CLI-only, never an MCP tool."""

from __future__ import annotations

import re
from pathlib import Path

from skink_memory.backends import build_memory_system
from skink_memory.goose_format import append_goose_memory
from skink_memory.provenance import PROVENANCE_META_KEY, import_provenance

_PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")


def read_facts(facts_file: Path) -> list[str]:
    text = facts_file.read_text(encoding="utf-8")
    return [paragraph.strip() for paragraph in _PARAGRAPH_SPLIT.split(text) if paragraph.strip()]


def import_to_goose(facts: list[str], goose_memory_dir: Path) -> None:
    for fact in facts:
        append_goose_memory(goose_memory_dir, fact)


def import_to_milamem(facts: list[str], storage_dir: Path, *, llm: str, embedding: str) -> None:
    memory = build_memory_system("milamem", storage_dir=storage_dir, llm=llm, embedding=embedding)
    for fact in facts:
        memory.retain(content=fact, metadata={PROVENANCE_META_KEY: import_provenance()})

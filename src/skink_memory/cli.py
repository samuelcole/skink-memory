"""Entry point: serves the MCP server, or runs the `import` subcommand."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from skink_memory.agent_maps import AgentMapStore
from skink_memory.backends import BACKENDS, DEFAULT_EMBEDDING, build_memory_system
from skink_memory.importer import import_to_goose, import_to_milamem, read_facts
from skink_memory.server import serve_stdio


def _serve_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="skink-memory")
    parser.add_argument("--backend", choices=BACKENDS, default="milamem")
    parser.add_argument("--storage", required=True, type=Path)
    parser.add_argument("--llm", required=True)
    parser.add_argument("--embedding", default=DEFAULT_EMBEDDING)
    return parser


def _import_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="skink-memory import")
    parser.add_argument("facts_file", type=Path)
    parser.add_argument("--to", choices=["milamem", "goose"], required=True)
    parser.add_argument("--storage", type=Path)
    parser.add_argument("--llm", default="none")
    parser.add_argument("--embedding", default=DEFAULT_EMBEDDING)
    parser.add_argument("--goose-memory-dir", type=Path)
    return parser


def run_serve(argv: list[str]) -> None:
    args = _serve_parser().parse_args(argv)
    memory = build_memory_system(
        args.backend, storage_dir=args.storage, llm=args.llm, embedding=args.embedding
    )
    asyncio.run(serve_stdio(memory, AgentMapStore(args.storage)))


def run_import(argv: list[str]) -> None:
    parser = _import_parser()
    args = parser.parse_args(argv)
    facts = read_facts(args.facts_file)
    if args.to == "goose":
        if args.goose_memory_dir is None:
            parser.error("--to goose requires --goose-memory-dir")
        import_to_goose(facts, args.goose_memory_dir)
    else:
        if args.storage is None:
            parser.error("--to milamem requires --storage")
        import_to_milamem(facts, args.storage, llm=args.llm, embedding=args.embedding)


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "import":
        run_import(argv[1:])
    else:
        run_serve(argv)

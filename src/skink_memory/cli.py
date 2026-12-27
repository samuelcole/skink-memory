"""Entry point: serves the MCP server, or runs the `import`, `export` or `info` subcommand."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from skink_memory.agent_maps import AgentMapStore
from skink_memory.backends import BACKENDS, DEFAULT_EMBEDDING, build_memory_system, load_model
from skink_memory.engine.design.storage_type.repository import StoreUnreadable
from skink_memory.importer import import_to_goose, import_to_milamem, read_facts
from skink_memory.milamem_config import LLM_CHOICES, NONE_LLM
from skink_memory.omp_exchange import BundleError, check_bundle, export_bundle, import_bundle, load_stores, read_bundle, write_bundle_dir
from skink_memory.omp_runtime import CAPABILITIES, OmpRuntime
from skink_memory.one_writer import StorageInUse, only_writer
from skink_memory.private_files import tighten_storage, write_private
from skink_memory.server import serve_omp_stdio, serve_stdio


def _serve_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="skink-memory")
    parser.add_argument("--backend", choices=BACKENDS, default="milamem")
    parser.add_argument("--surface", choices=["heams", "omp"], default="heams", help="omp: the Open Memory Protocol runtime calls (milamem only)")
    parser.add_argument("--storage", required=True, type=Path)
    parser.add_argument("--llm", choices=LLM_CHOICES, required=True, help="client: think with the model of the app that started this server, over MCP sampling")
    parser.add_argument("--embedding", default=DEFAULT_EMBEDDING)
    return parser


def _import_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="skink-memory import")
    parser.add_argument("facts_file", type=Path, help="a facts file, or with --format omp an OMP export: inline JSON, a bundle directory, or a .tar or .zip")
    parser.add_argument("--format", choices=["facts", "omp"], default="facts")
    parser.add_argument("--to", choices=["milamem", "goose"], required=True)
    parser.add_argument("--storage", type=Path)
    parser.add_argument("--llm", choices=[NONE_LLM], default=NONE_LLM, help="an import has no client to ask, so it runs without a model")
    parser.add_argument("--embedding", default=DEFAULT_EMBEDDING)
    parser.add_argument("--goose-memory-dir", type=Path)
    return parser


def run_serve(argv: list[str]) -> None:
    parser = _serve_parser()
    args = parser.parse_args(argv)
    if args.surface == "omp" and args.backend != "milamem":
        parser.error("--surface omp requires --backend milamem")
    if args.surface == "omp" and args.llm != NONE_LLM:
        parser.error("--surface omp takes --llm none: --llm client needs the heams surface's MCP session")
    # A store that can't be read is refused before the slow part, not after it.
    _check_storage(args.storage)
    # Before taking the folder, because it can take a minute: a server whose app
    # is gone notices only after that, and the next would wait for it. All that's
    # read from the store is read after, since another may have written meanwhile.
    load_model(storage_dir=args.storage, llm=args.llm, embedding=args.embedding)
    with only_writer(args.storage):
        memory = build_memory_system(
            args.backend, storage_dir=args.storage, llm=args.llm, embedding=args.embedding
        )
        if args.surface == "omp":
            asyncio.run(serve_omp_stdio(OmpRuntime(args.storage, memory)))
            return
        asyncio.run(serve_stdio(memory, AgentMapStore(args.storage)))


def _export_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="skink-memory export")
    parser.add_argument("--storage", required=True, type=Path)
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--out", type=Path, help="inline export file to write; stdout if neither is given")
    target.add_argument("--bundle", type=Path, help="bundle directory to write: manifest.json and JSON Lines files")
    return parser


def _check_storage(storage: Path) -> None:
    # Even if reading fails, an older store should no longer be public.
    tighten_storage(storage)
    load_stores(storage)


def _write_export(out: Path, text: str) -> None:
    target = out.resolve()  # a link stays a link
    # A pipe or a terminal has no file to replace, and nor has this process's own
    # output, whatever the shell sent it to.
    own = str(out).startswith(("/dev/stdout", "/dev/stderr", "/dev/fd/", "/proc/self/fd/"))
    if own or out.exists() and not out.is_file():
        out.write_text(text, encoding="utf-8")
    else:
        write_private(target, text)


def run_export(argv: list[str]) -> None:
    parser = _export_parser()
    args = parser.parse_args(argv)
    _check_storage(args.storage)
    if not args.storage.is_dir():
        parser.error(f"there is no memory storage at {args.storage}")
    if args.out and not args.out.resolve().parent.is_dir():
        parser.error(f"there is no folder {args.out.resolve().parent}")
    with only_writer(args.storage):
        export = export_bundle(args.storage)
    if args.bundle is not None:
        write_bundle_dir(export, args.bundle)
        return
    text = json.dumps(export, indent=2, ensure_ascii=False) + "\n"
    if args.out is None:
        sys.stdout.write(text)
    else:
        _write_export(args.out, text)


def run_import(argv: list[str]) -> None:
    parser = _import_parser()
    args = parser.parse_args(argv)
    if args.format == "omp":
        if args.to != "milamem" or args.storage is None:
            parser.error("--format omp requires --to milamem and --storage")
        try:
            bundle = read_bundle(args.facts_file)
            check_bundle(bundle)  # a refused one leaves no storage behind
            _check_storage(args.storage)
            with only_writer(args.storage):
                receipt = import_bundle(bundle, args.storage, embedding=args.embedding)
        except BundleError as error:
            parser.error(f"not an OMP bundle: {error}")
        for entry in receipt:
            sys.stdout.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return
    facts = read_facts(args.facts_file)
    if args.to == "goose":
        if args.goose_memory_dir is None:
            parser.error("--to goose requires --goose-memory-dir")
        import_to_goose(facts, args.goose_memory_dir)
    else:
        if args.storage is None:
            parser.error("--to milamem requires --storage")
        _check_storage(args.storage)
        with only_writer(args.storage):
            import_to_milamem(facts, args.storage, llm=args.llm, embedding=args.embedding)


# Skink's agent tells the person that their memories are still there.
UNREADABLE = 3


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    try:
        _run(argv)
    except StorageInUse as error:
        sys.exit(f"skink-memory: {error}")
    except StoreUnreadable as error:
        print(f"skink-memory: {error}", file=sys.stderr)
        sys.exit(UNREADABLE)


def _run(argv: list[str]) -> None:
    if argv and argv[0] == "import":
        run_import(argv[1:])
    elif argv and argv[0] == "export":
        run_export(argv[1:])
    elif argv == ["info"]:
        sys.stdout.write(json.dumps(CAPABILITIES, indent=2) + "\n")
    else:
        run_serve(argv)

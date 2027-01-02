"""Keeps the files with the person's words, and the sites they use, readable
only by the account that owns them.

They're made that way: a file that's tightened after it's written could have
been opened by someone else in between. An older store is tightened when it's
opened, its folder first, which already keeps everyone else out of the rest.

On Windows these permissions don't exist, and files and folders get the access of
the folder they're in. In a person's own profile, that's the person,
administrators and the system.
"""

from __future__ import annotations

import json
import os
import re
import stat
import sys
import tempfile
from pathlib import Path

if os.name != "nt":
    import fcntl

_FOR_OTHERS = 0o077
# What agent_maps.py calls its files, and did call its temporary ones.
_MAP_FILE = re.compile(r"[0-9a-f]{32}\.(json|tmp)|\.[0-9a-f]{32}\.json\.[a-z0-9_]{8}\.tmp")
_STORE_FILES = ("raw.json", "canonical.json", "canonical.embeddings.json", "skink-origin", "omp-idempotency.json", "turns.json", "ai-history.jsonl", "writer.lock")
_TEMP = re.compile(r"\.(.+)\.[a-z0-9_]{8}\.tmp")


def private_dir(path: Path) -> None:
    """Makes the folder if it isn't there. One that is stays as it was."""
    # On Windows, Python would turn 0o700 into an access list that names its owner
    # but not the person. What's saved there as an administrator can belong to all
    # administrators, and the person couldn't read it afterwards.
    try:
        path.mkdir(mode=0o777 if os.name == "nt" else 0o700, parents=True)
    except FileExistsError:
        if not path.is_dir():
            raise
    else:
        _tighten(path, directory=True)


def write_private(path: Path, data: str | bytes, *, sync: bool = False) -> None:
    """Replaces the whole file at once, so a write that fails, or a crash, leaves
    the old one. A new file, because the old one can already be open to others.
    `sync`: it's on the disk before this returns."""
    private_dir(path.parent)
    file, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(file, "wb") as handle:
            tighten_file(Path(temporary))
            handle.write(data.encode("utf-8") if isinstance(data, str) else data)
            if sync:
                handle.flush()
                _to_disk(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        os.unlink(temporary)
        raise


def _to_disk(file: int) -> None:
    """On a Mac, fsync alone leaves it in the disk's own memory."""
    if sys.platform == "darwin":
        try:
            fcntl.fcntl(file, fcntl.F_FULLFSYNC)
            return
        except OSError:
            pass  # a network disk may not know it
    os.fsync(file)


def append_private(path: Path, text: str, *, sync: bool = False) -> None:
    """`sync`: as in `write_private`."""
    private_dir(path.parent)
    path = path.resolve()  # through a link, the words end up there
    with open(path, "a", encoding="utf-8", opener=lambda name, flags: os.open(name, flags, 0o600)) as handle:
        tighten_file(path)
        handle.write(text)
        if sync:
            handle.flush()
            _to_disk(handle.fileno())


def open_storage(storage: Path) -> None:
    """Makes the storage folder, or tightens a store from before. Only the folder
    and the files skink-memory keeps there: any others aren't its to change, and
    nor is a folder that only happens to be named as the storage."""
    private_dir(storage)
    tighten_storage(storage)


def tighten_storage(storage: Path) -> None:
    """Restrict existing files without creating a store or taking its lock."""
    if os.name == "nt":
        return
    try:
        storage = storage.resolve(strict=True)
    except (OSError, RuntimeError):  # Python 3.12 reports link loops as RuntimeError
        return  # load_stores distinguishes missing from unreadable
    folders = [storage]
    files = [storage / name for name in _STORE_FILES]
    maps = False
    for folder in (storage / "agent-maps", storage / "site-tools"):
        try:
            if folder.is_dir() and not folder.is_symlink():
                found = [p for p in folder.iterdir() if _MAP_FILE.fullmatch(p.name) and _regular(p)]
                if found:
                    maps = True
                    folders.append(folder)
                    files.extend(found)
        except OSError as error:
            _refused(folder, error)
    if not maps and not _holds_memories(storage):
        return
    for folder in folders:
        _tighten(folder, directory=True)
    try:
        for path in storage.iterdir():
            match = _TEMP.fullmatch(path.name)
            if match and match[1] in _STORE_FILES:
                files.append(path)
    except OSError as error:
        _refused(storage, error)
    for path in files:
        tighten_file(path)


def discard_interrupted_writes(storage: Path) -> None:
    """Called by the sole writer with cache readers drained. Interrupted
    replacements can still hold words even after a later successful write."""
    for path in storage.iterdir():
        temporary = _TEMP.fullmatch(path.name)
        if temporary and temporary[1] in ("raw.json", "canonical.json", "canonical.embeddings.json", "ai-history.jsonl"):
            if stat.S_ISREG(path.lstat().st_mode):
                path.unlink()


def _regular(path: Path) -> bool:
    try:
        return stat.S_ISREG(path.lstat().st_mode)
    except OSError:
        return False


def _holds_memories(storage: Path) -> bool:
    """By names that nothing else is likely to use. `raw.json` alone could be
    anyone's, and an export leaves a lock and an origin in any folder it's given."""
    if any(_regular(storage / name) for name in ("canonical.embeddings.json", "omp-idempotency.json")):
        return True
    # Even both generic names can occur in an unrelated folder. One valid
    # store file suffices when its companion is missing or unreadable.
    return any(_store_file(storage / name) for name in ("raw.json", "canonical.json"))


def _store_file(path: Path) -> bool:
    if not _regular(path):
        return False
    from .engine.design.storage_type.store_state import CanonicalMemoryStoreState, RawMemoryStoreState

    model = RawMemoryStoreState if path.name == "raw.json" else CanonicalMemoryStoreState
    try:
        data = json.loads(path.read_bytes())
        if model is RawMemoryStoreState and isinstance(data, list):
            data = {"records": data}  # early stores were bare arrays
        records = model.model_validate(data).records
        return bool(records) or ("schema_version" in data and data.get("records") == [])
    except (OSError, ValueError, RecursionError):
        return False


def tighten_file(path: Path) -> None:
    _tighten(path, directory=False)


def _tighten(path: Path, *, directory: bool) -> None:
    if os.name == "nt":
        return
    try:
        found = path.lstat()
        # A link's own permissions mean nothing, and what it leads to isn't here.
        expected = stat.S_ISDIR if directory else stat.S_ISREG
        if expected(found.st_mode) and found.st_mode & _FOR_OTHERS:
            path.chmod(stat.S_IMODE(found.st_mode) & ~_FOR_OTHERS)
            if path.lstat().st_mode & _FOR_OTHERS:
                raise OSError("this disk doesn't keep permissions")
    except FileNotFoundError:
        pass  # not written yet
    except OSError as error:
        _refused(path, error)


def _refused(path: Path, error: OSError) -> None:
    # Another account's folder, or a disk without permissions. Memory still works
    # there, as it did.
    print(f"skink-memory: other accounts may be able to read {path}: {error}", file=sys.stderr)

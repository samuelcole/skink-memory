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

import os
import re
import stat
import sys
import tempfile
from pathlib import Path

_FOR_OTHERS = 0o077
# What agent_maps.py calls its files, and did call its temporary ones.
_MAP_FILE = re.compile(r"[0-9a-f]{32}\.(json|tmp)")


def private_dir(path: Path) -> None:
    """Makes the folder if it isn't there. One that is stays as it was."""
    # On Windows, Python would turn 0o700 into an access list that names its owner
    # but not the person. What's saved there as an administrator can belong to all
    # administrators, and the person couldn't read it afterwards.
    path.mkdir(mode=0o777 if os.name == "nt" else 0o700, parents=True, exist_ok=True)


def write_private(path: Path, data: str | bytes) -> None:
    """Replaces the whole file at once, so a write that fails, or a crash, leaves
    the old one. A new file, because the old one can already be open to others."""
    private_dir(path.parent)
    file, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(file, "wb") as handle:
            handle.write(data.encode("utf-8") if isinstance(data, str) else data)
        os.replace(temporary, path)
    except BaseException:
        os.unlink(temporary)
        raise


def append_private(path: Path, text: str) -> None:
    private_dir(path.parent)
    path = path.resolve()  # through a link, the words end up there
    _tighten(path)
    with open(path, "a", encoding="utf-8", opener=lambda name, flags: os.open(name, flags, 0o600)) as handle:
        handle.write(text)


def open_storage(storage: Path) -> None:
    """Makes the storage folder, or tightens a store from before. Only the folder
    and the files skink-memory keeps there: any others aren't its to change, and
    nor is a folder that only happens to be named as the storage."""
    private_dir(storage)
    if os.name == "nt":
        return
    storage = storage.resolve()  # a link to it is as good as its name
    ours, maps = [storage], False
    for name in ("raw.json", "canonical.json", "canonical.embeddings.json", "skink-origin", "omp-idempotency.json", "writer.lock"):
        ours.append(storage / name)
    for folder in (storage / "agent-maps", storage / "site-tools"):
        try:
            if folder.is_dir() and not folder.is_symlink():
                found = [path for path in folder.iterdir() if _MAP_FILE.fullmatch(path.name)]
                maps = maps or bool(found)
                ours += [folder, *found]
        except OSError as error:
            _refused(folder, error)
    if not maps and not _holds_memories(storage):
        return
    for path in ours:
        _tighten(path)


def _holds_memories(storage: Path) -> bool:
    """By names that nothing else is likely to use. `raw.json` alone could be
    anyone's, and an export leaves a lock and an origin in any folder it's given."""
    return (
        all(os.path.lexists(storage / name) for name in ("raw.json", "canonical.json"))
        or os.path.lexists(storage / "canonical.embeddings.json")
        or os.path.lexists(storage / "omp-idempotency.json")
    )


def _tighten(path: Path) -> None:
    try:
        found = path.lstat()
        # A link's own permissions mean nothing, and what it leads to isn't here.
        if not stat.S_ISLNK(found.st_mode) and found.st_mode & _FOR_OTHERS:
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

"""Keeps the files with the person's words, and the sites they use, readable
only by the account that owns them.

They're made that way: a file that's tightened after it's written could have
been opened by someone else in between. An older store is tightened when it's
opened, its folder first, which already keeps everyone else out of the rest.

On Windows these permissions don't exist. Python gives a folder made here to its
owner, administrators and the system alone, and files get what their folder has.
An older folder there keeps the access it had.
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
    path.mkdir(mode=0o700, parents=True, exist_ok=True)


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
    """Makes the storage folder, or tightens one from before. Only the folder and
    the files skink-memory keeps there: any others aren't its to change."""
    private_dir(storage)
    if os.name == "nt":
        return
    storage = storage.resolve()  # a link to it is as good as its name
    ours = [storage]
    for name in ("raw.json", "canonical.json", "canonical.embeddings.json", "skink-origin", "omp-idempotency.json", "writer.lock"):
        ours.append(storage / name)
    for folder in (storage / "agent-maps", storage / "site-tools"):
        try:
            if folder.is_dir() and not folder.is_symlink():
                ours += [folder, *(path for path in folder.iterdir() if _MAP_FILE.fullmatch(path.name))]
        except OSError as error:
            _refused(folder, error)
    for path in ours:
        _tighten(path)


def _tighten(path: Path) -> None:
    try:
        found = path.lstat()
        # A link's own permissions mean nothing, and what it leads to isn't here.
        if not stat.S_ISLNK(found.st_mode) and found.st_mode & _FOR_OTHERS:
            path.chmod(stat.S_IMODE(found.st_mode) & ~_FOR_OTHERS)
    except FileNotFoundError:
        pass  # not written yet
    except OSError as error:
        _refused(path, error)


def _refused(path: Path, error: OSError) -> None:
    # Another account's folder, or a disk without permissions. Memory still works
    # there, as it did.
    print(f"skink-memory: other accounts may be able to read {path}: {error}", file=sys.stderr)

"""Lets one process at a time write to a storage folder.

A save reads the whole store, waits for a model to judge, then writes the store
back. With two processes, one's saves would replace the other's.
"""

from __future__ import annotations

import os
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from skink_memory.private_files import open_storage

if os.name == "nt":
    import msvcrt
else:
    import fcntl

# A server that was just told to end can still be finishing a save.
WAIT_S = 10.0


class StorageInUse(RuntimeError):
    pass


def _locked(file: int) -> bool:
    """Whether this process holds it now. Some network disks can't lock files:
    there, memory works as it would without this, rather than never."""
    try:
        if os.name == "nt":
            msvcrt.locking(file, msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (BlockingIOError, PermissionError):
        return False
    except OSError as error:
        print(f"skink-memory: this storage can't be locked: {error}", file=sys.stderr)
    return True


@contextmanager
def only_writer(storage: Path, wait: float = WAIT_S) -> Iterator[None]:
    """Holds `storage` until the block ends. The system lets go of it when the
    process ends, however it ends, so the file left behind means nothing."""
    open_storage(storage)
    file = os.open(storage / "writer.lock", os.O_RDWR | os.O_CREAT, 0o600)
    try:
        deadline = time.monotonic() + wait
        while not _locked(file):
            if time.monotonic() >= deadline:
                raise StorageInUse("another process is using this memory storage")
            time.sleep(0.1)
        yield
    finally:
        os.close(file)

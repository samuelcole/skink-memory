"""Which AIs made and saw each memory, oldest first (SKK-861).

A file of its own beside the memories, `ai-history.jsonl`. It can't be in them: a
save reads the memories, waits for its AI and writes them all back, and would wipe
what another chat noted meanwhile.

One line for each memory, kind and AI, the first time only, so that daily use adds
nothing. It's on the disk before the AI is sent anything, so a crash can't hide that.
An entry means "was about to be sent", not "was received". If the disk refuses it,
the AI is asked all the same, and the line is tried again with the next one.

- `made`: the memory was written with this AI. Without one, nobody knows.
- `seen`: it was shown the memory, or the person told it the same thing.
- `chat`: it was sent a chat whose answers can repeat the memory.
- `gap`: an older Skink, which notes nothing, used the store before this.

It holds IDs and names of AIs, never words. No tool returns it and no export has it.
"""

from __future__ import annotations

import json
import sys
import threading
from collections.abc import Callable, Collection, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from skink_memory.private_files import append_private, write_private

if TYPE_CHECKING:
    from .design.storage_type.store_state import CanonicalMemoryStoreState, RawMemoryStoreState

FILE_NAME = "ai-history.jsonl"
AI_META_KEY = "skink/ai"
# An AI that had a memory in one of these ways isn't noted again for a later one.
_COVERED_BY = {"made": ("made",), "seen": ("made", "seen"), "chat": ("made", "seen", "chat"), "gap": ("gap",)}


def valid_ai(value: Any) -> dict[str, str] | None:
    """The facts the app's task records keep about an AI, and nothing else, or
    None if they aren't all there: then it's an AI nobody can name."""
    if not isinstance(value, dict):
        return None
    ai = {}
    for key in ("connection", "model", "servingProvider", "zeroRetention"):
        if key not in value and key == "servingProvider":
            continue
        text = value.get(key)
        if not isinstance(text, str) or not 1 <= len(text) <= 256 or not all("!" <= c <= "~" for c in text):
            return None
        ai[key] = text
    return ai if ai["zeroRetention"] in ("yes", "no", "unknown") else None


@dataclass
class Asking:
    """The AI that one call's questions go to."""

    ai: dict[str, str] | None
    # Who did answer, when the reply names another than was expected.
    served: dict[str, str] | None = None


ASKING: ContextVar[Asking | None] = ContextVar("asking", default=None)
_history: ContextVar["AIHistory | None"] = ContextVar("ai_history", default=None)
_shown: ContextVar[tuple[str, ...] | None] = ContextVar("shown_memories", default=None)


class Undeclared(RuntimeError):
    """A question to an AI that doesn't say which memories are in it."""


@contextmanager
def showing(ids: Iterable[str]) -> Iterator[None]:
    """Around every question to an AI: the IDs of the memories it shows, or ()."""
    token = _shown.set(tuple(ids))
    try:
        yield
    finally:
        _shown.reset(token)


@contextmanager
def noting(history: "AIHistory | None") -> Iterator[None]:
    """Where the questions asked in this context are noted."""
    token = _history.set(history)
    try:
        yield
    finally:
        _history.reset(token)


def asked(ask: Callable[[], str]) -> str:
    """Notes what the question shows, then asks it. The one way to an AI."""
    shown = _shown.get()
    if shown is None:
        raise Undeclared("say which memories this question shows, with ai_history.showing()")
    note_seen(shown)
    reply = ask()
    asking = ASKING.get()
    if asking is not None and asking.served is not None:
        note_seen(shown, asking.served)
    return reply


def note_seen(ids: Collection[str], ai: dict[str, str] | None = None) -> None:
    history, asking = _history.get(), ASKING.get()
    if history is not None and ids:
        history.note(ids, "seen", ai or (asking.ai if asking is not None else None))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _key(ai: dict[str, str] | None) -> str:
    return json.dumps(ai, sort_keys=True)


class AIHistory:
    """One for each folder and process: see `history_in`. Safe from any thread,
    because a chat's recall doesn't wait for a save."""

    def __init__(self, folder: Path) -> None:
        self.path = folder / FILE_NAME
        self._lock = threading.Lock()
        self._entries: dict[str, list[dict[str, Any]]] = {}
        self._unsaved: list[dict[str, Any]] = []
        self._stale = False  # the file has lines of memories that are gone
        self._read_as: Any = ()  # what the file was when it was read; () is never
        self._newest = ""
        # The store's memories when it was last read or saved, and those of them
        # that were folded into another. None: not known.
        self._live: set[str] | None = None
        self._folded: set[str] = set()

    # Each public method takes the lock; the others need it held.

    def note(self, ids: Collection[str], kind: str, ai: dict[str, str] | None, *, new: bool = False) -> bool:
        """Whether it's on the disk. An ID that isn't a memory's is passed over:
        it was erased since it was recalled. `new`: about to be saved."""
        with self._lock:
            self._read()
            at = self._time()
            self._add(
                {"memory": i, "kind": kind, "at": at, "ai": ai}
                for i in dict.fromkeys(ids)
                if (new or self._live is None or i in self._live) and not self._covered(i, kind, ai)
            )
            return self._write()

    def copy(self, source: str, target: str) -> None:
        """`target` has the same words as `source`, or a person's edit of them."""
        with self._lock:
            self._read()
            self._copy(source, target)
            self._write()

    def of(self, memory_id: str) -> list[dict[str, Any]]:
        """Its list, oldest first."""
        with self._lock:
            self._read()
            entries: list[dict[str, Any]] = []
            for line in sorted(self._entries.get(memory_id, ()), key=lambda line: line["at"]):
                if not any(e["kind"] in _COVERED_BY[line["kind"]] and e["ai"] == line["ai"] for e in entries):
                    entries.append({key: line[key] for key in ("kind", "at", "ai")})
            return entries

    def opened(self, raw: RawMemoryStoreState, canonical: CanonicalMemoryStoreState) -> None:
        """The store was read, before anything is asked or changed. An older Skink
        leaves its mark off what it saves, so it may have shown these to any AI."""
        with self._lock:
            self._read()
            self._look(canonical)
            if (raw.records and not raw.ai_history) or (canonical.records and not canonical.ai_history):
                at = self._time()
                self._add(
                    {"memory": i, "kind": "gap", "at": at, "ai": None}
                    for i in sorted(self._live or ())
                    if not self._covered(i, "gap", None)
                )
            self._write()

    def saving(self, canonical: CanonicalMemoryStoreState) -> None:
        """Right before memories made or compared with an AI are saved."""
        with self._lock:
            self._read()
            asking = ASKING.get()
            if asking is not None and self._live is not None:
                at = self._time()
                for record in canonical.records:
                    source = (record.metadata.get("skink/provenance") or {}).get("source")
                    # No AI writes the app's own record of a visit.
                    if record.id in self._live or record.status == "deleted" or source == "observed":
                        continue
                    if asking.served is not None:
                        self._add([{"memory": record.id, "kind": "made", "at": at, "ai": asking.served}])
                    if asking.ai is not None:
                        kind = "made" if asking.served is None else "seen"
                        self._add([{"memory": record.id, "kind": kind, "at": at, "ai": asking.ai}])
            for record in canonical.records:
                if record.id not in self._folded and _folds(record):
                    self._copy(record.id, record.superseded_by)
            self._write()

    def saved(self, canonical: CanonicalMemoryStoreState) -> None:
        """Takes out the lines of memories that are gone for good."""
        with self._lock:
            self._read()
            self._look(canonical)
            self._write()

    def _look(self, canonical: CanonicalMemoryStoreState) -> None:
        self._live = {record.id for record in canonical.records if record.status != "deleted"}
        self._folded = {record.id for record in canonical.records if _folds(record)}
        gone = self._entries.keys() - self._live
        for memory_id in gone:
            del self._entries[memory_id]
        if gone:
            self._stale = True
            self._unsaved = [line for line in self._unsaved if line["memory"] in self._live]

    def _time(self) -> str:
        # Never before the newest entry, though the clock was set back.
        return max(_now(), self._newest)

    def _covered(self, memory_id: str, kind: str, ai: dict[str, str] | None) -> bool:
        return any(e["kind"] in _COVERED_BY[kind] and e["ai"] == ai for e in self._entries.get(memory_id, ()))

    def _copy(self, source: str, target: str) -> None:
        # Again if it's from earlier, so that the older one's maker comes first.
        since = {(e["kind"], _key(e["ai"])): e["at"] for e in reversed(self._entries.get(target, []))}
        self._add(
            {**line, "memory": target}
            for line in list(self._entries.get(source, ()))
            if line["at"] < since.get((line["kind"], _key(line["ai"])), "~")
        )

    def _add(self, lines: Iterable[dict[str, Any]]) -> None:
        for line in lines:
            self._entries.setdefault(line["memory"], []).append(line)
            self._newest = max(self._newest, line["at"])
            self._unsaved.append(line)

    def _file(self) -> Any:
        try:
            found = self.path.stat()
        except FileNotFoundError:
            return None
        return found.st_ino, found.st_size, found.st_mtime_ns

    def _read(self) -> None:
        try:
            if self._read_as != () and self._file() == self._read_as:
                return
            data = self.path.read_bytes() if self._file() is not None else b""
        except OSError as error:
            _say(error)
            return
        self._entries = {}
        self._newest = ""
        for text in data.splitlines():
            line = _line(text)  # a damaged one tells nothing
            if line is not None:
                self._entries.setdefault(line["memory"], []).append(line)
                self._newest = max(self._newest, line["at"])
        self._read_as = self._file()
        unsaved, self._unsaved = self._unsaved, []
        self._add(unsaved)

    def _write(self) -> bool:
        if not self._unsaved and not self._stale:
            return True
        try:
            if self._stale:
                lines = [line for entries in self._entries.values() for line in entries]
                write_private(self.path, "".join(map(_text, lines)), sync=True)
            else:
                # First a new line: a crash can have cut the last one short.
                torn = self._file() is not None and not _ends_a_line(self.path)
                append_private(self.path, "\n" * torn + "".join(map(_text, self._unsaved)), sync=True)
            self._read_as = self._file()
        except OSError as error:
            _say(error)
            return False
        self._unsaved, self._stale = [], False
        return True


def _folds(record: Any) -> bool:
    """Whether another memory that says the same was kept in its place."""
    return record.status == "superseded" and record.consolidation_reason == "deduplicated" and bool(record.superseded_by)


def _text(line: dict[str, Any]) -> str:
    return json.dumps(line) + "\n"


def _line(text: bytes) -> dict[str, Any] | None:
    try:
        line = json.loads(text)
        ai = line["ai"]
        if (
            isinstance(line["memory"], str)
            and line["kind"] in _COVERED_BY
            and isinstance(line["at"], str)
            and (ai is None or valid_ai(ai) == ai)
        ):
            return {key: line[key] for key in ("memory", "kind", "at", "ai")}
    except (ValueError, TypeError, KeyError, RecursionError):
        pass
    return None


def _ends_a_line(path: Path) -> bool:
    with open(path, "rb") as handle:
        if handle.seek(0, 2) == 0:
            return True
        handle.seek(-1, 2)
        return handle.read(1) == b"\n"


def _say(error: OSError) -> None:
    # No path, ID or name of an AI: only that it failed, and why.
    print(f"skink-memory: which AIs saw a memory couldn't be noted: {error.strerror}", file=sys.stderr)


_open: dict[Path, AIHistory] = {}
_opening = threading.Lock()


def history_in(folder: Path) -> AIHistory:
    """The folder's one history. The list, the exchange and the engine all save
    the same store, and each must know what the others noted."""
    with _opening:
        return _open.setdefault(folder.resolve(), AIHistory(folder.resolve()))

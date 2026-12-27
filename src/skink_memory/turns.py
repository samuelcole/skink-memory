"""Saves a message once, however often the client sends it (SKK-556).

The client can lose the answer to a save: it quits, or stops waiting. It then
sends the message again. The words, the task and the time can't tell that from
someone saying the same thing twice, so the client gives each message a random ID.

A save writes two files, and a crash can come between them. So before either,
it's noted here which record is about to be written, and to which file last.
Before the next write of any kind, `settle` looks whether that record is there.
If it is, the save was done. If not, what there is of it is taken out, and the
client can send the message again.

The index holds no words. It isn't exported, and no tool returns it.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from skink_memory.engine.heams_api.base import FAILED_TO_RETAIN, StoreUnreadable
from skink_memory.engine.keep import SAVING
from skink_memory.private_files import write_private

TURN_META_KEY = "skink/turn_id"
INDEX_NAME = "turns.json"
KEPT_S = 8 * 86400  # the client tries for seven days
_ID = re.compile(r"[0-9a-f]{32}")


class Stores(Protocol):
    def _load_raw_store(self) -> Any: ...

    def _load_canonical_store(self) -> Any: ...

    def _save_raw_store(self, raw_store: Any) -> None: ...


class OtherTask(ValueError):
    """The ID belongs to a message in another task."""


def now() -> float:
    return time.time()


def valid_turn_id(value: Any) -> bool:
    return isinstance(value, str) and _ID.fullmatch(value) is not None


def _load(path: Path) -> dict[str, dict[str, Any]]:
    """Damaged, it's as if there were none: a message may then be saved twice,
    but saving goes on. One that can't be read may be whole, and the next save
    would replace it, so then nothing is written: OSError."""
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return {}
    try:
        turns = json.loads(data)["turns"]
        return {
            turn: entry
            for turn, entry in turns.items()
            if valid_turn_id(turn)
            and isinstance(entry["chat"], str)
            and isinstance(entry["at"], (int, float))
            and isinstance(entry["said"], str)
            and ("record" not in entry or isinstance(entry["record"], str) and isinstance(entry["canonical"], bool))
        }
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
        return {}


class Turns:
    """Used by one write at a time, in a folder with one writer."""

    def __init__(self, folder: Path, stores: Stores) -> None:
        self.path = folder / INDEX_NAME
        self.stores = stores
        self._turns: dict[str, dict[str, Any]] | None = None

    @property
    def turns(self) -> dict[str, dict[str, Any]]:
        if self._turns is None:
            self._turns = _load(self.path)
        return self._turns

    def _current(self) -> dict[str, dict[str, Any]]:
        # A clock that's set back keeps them longer, never shorter.
        return {t: e for t, e in self.turns.items() if "record" in e or now() - e["at"] <= KEPT_S}

    def _save(self) -> None:
        # On the disk before the stores are: a power cut mustn't reorder them.
        write_private(self.path, json.dumps({"turns": self.turns}), sync=True)

    def settle(self) -> None:
        """Finds out what became of a save that didn't come to its end. Before
        any other write, which could change what tells."""
        unsure = [turn for turn, entry in self.turns.items() if "record" in entry]
        kept = self._current()
        if not unsure and len(kept) == len(self.turns):
            return
        self._turns = kept
        for turn in unsure:
            if self._saved(self.turns[turn]):
                self._done(self.turns[turn])
            else:
                self._take_out(self.turns[turn]["record"])
                del self.turns[turn]
        self._try_save()

    def _try_save(self) -> None:
        """If it can't, what's in the file goes on counting, so the next
        `settle` looks again."""
        try:
            self._save()
        except OSError:
            self._turns = None

    def _saved(self, entry: dict[str, Any]) -> bool:
        if entry["canonical"]:
            records = self.stores._load_canonical_store().records
            return any(record.raw_source_id == entry["record"] for record in records)
        return any(record.id == entry["record"] for record in self.stores._load_raw_store().records)

    def _take_out(self, raw_id: str) -> None:
        raw = self.stores._load_raw_store()
        left = [record for record in raw.records if record.id != raw_id]
        if len(left) != len(raw.records):
            raw.records[:] = left
            self.stores._save_raw_store(raw)

    @staticmethod
    def _done(entry: dict[str, Any]) -> None:
        entry.pop("record", None)
        entry.pop("canonical", None)

    def once(self, turn: str, chat: str, save: Callable[[], str], *, final: Callable[[str], bool] = lambda said: False) -> str:
        """What `save` answers, or what it answered before. Call `settle` first.
        `final`: whether an answer stands although nothing was written."""
        known = self.turns.get(turn)
        if known is not None:
            if known["chat"] != chat:
                raise OtherTask
            if "record" in known:  # `settle` couldn't write
                return f"{FAILED_TO_RETAIN}an earlier try isn't settled"
            return known["said"]

        def noted(raw_id: str, canonical_last: bool, said: str) -> None:
            self._note(turn, {"chat": chat, "at": now(), "said": said, "record": raw_id, "canonical": canonical_last})

        token = SAVING.set(noted)
        try:
            said = save()
        finally:
            SAVING.reset(token)
        if final(said):
            try:
                self._note(turn, {"chat": chat, "at": now(), "said": said})
            except OSError as error:
                # Sent again, it could get another answer. So this is none.
                return f"{FAILED_TO_RETAIN}{error}"
            return said
        try:
            if said.startswith(FAILED_TO_RETAIN):
                self.settle()
            elif turn in self.turns:
                self._done(self.turns[turn])
                self._try_save()
        except (OSError, StoreUnreadable):
            pass  # the next `settle` sees to it
        return said

    def _note(self, turn: str, entry: dict[str, Any]) -> None:
        before = dict(self.turns)
        self._turns = self._current()
        self._turns[turn] = entry
        try:
            self._save()
        except BaseException:
            self._turns = before
            raise

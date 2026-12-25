import json
import os
import tempfile
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from .canonical_projection import CanonicalMemoryRecord
from .raw_records import RawMemoryRecord
from .store_state import CanonicalMemoryStoreState, RawMemoryStoreState

Record = TypeVar("Record", bound=BaseModel)


class StoreUnreadable(RuntimeError):
    """A store that's there but can't be read. It must never pass for an empty
    one: the next save would replace every memory in it."""

    def __init__(self, path: str, reason: object):
        super().__init__(f"can't read the memories in {path}, so nothing was changed: {reason}")


def load_json_object(path: str) -> Any | None:
    """What the file holds, or None if there's no file."""
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError as error:
        # A link to nowhere may lead to a disk that isn't connected.
        if os.path.islink(path):
            raise StoreUnreadable(path, error) from error
        return None
    # A ValueError is text that isn't UTF-8 or JSON.
    except (OSError, ValueError) as error:
        raise StoreUnreadable(path, error) from error


def _read_records(path: str, items: Any, model: type[Record]) -> list[Record]:
    if not isinstance(items, list):
        raise StoreUnreadable(path, "it has no list of records")
    records = []
    for number, item in enumerate(items, start=1):
        try:
            records.append(model.model_validate(item))
        except ValidationError as error:
            # Pydantic's own message quotes the memory, and this one is printed.
            fields = sorted({".".join(map(str, e["loc"])) or "record" for e in error.errors()})
            raise StoreUnreadable(path, f"record {number} has an unknown form ({', '.join(fields)})") from None
    return records


def _read_schema_version(path: str, raw: Any, supported: int) -> int:
    if not isinstance(raw, dict):
        raise StoreUnreadable(path, "it isn't a memory store")
    version = raw.get("schema_version", supported)
    if not isinstance(version, int):
        raise StoreUnreadable(path, "its version isn't a number")
    if version > supported:
        raise StoreUnreadable(path, "a later version of skink-memory wrote it")
    return version


def load_raw_store(path: str, *, schema_version: int) -> RawMemoryStoreState:
    raw = load_json_object(path)
    if raw is None:
        return RawMemoryStoreState(schema_version=schema_version)
    if isinstance(raw, list):
        raw = {"records": raw}
    return RawMemoryStoreState(
        schema_version=_read_schema_version(path, raw, schema_version),
        records=_read_records(path, raw.get("records"), RawMemoryRecord),
    )


def load_canonical_store(
    path: str,
    *,
    schema_version: int,
) -> CanonicalMemoryStoreState:
    raw = load_json_object(path)
    if raw is None:
        return CanonicalMemoryStoreState(schema_version=schema_version)
    version = _read_schema_version(path, raw, schema_version)
    pending_consolidation_ids = raw.get("pending_consolidation_ids", [])
    if not isinstance(pending_consolidation_ids, list):
        # Only which memories to compare next, so nothing is lost without it.
        pending_consolidation_ids = []
    return CanonicalMemoryStoreState(
        schema_version=version,
        records=_read_records(path, raw.get("records"), CanonicalMemoryRecord),
        pending_consolidation_ids=pending_consolidation_ids,
    )


def save_store(
    path: str, state: RawMemoryStoreState | CanonicalMemoryStoreState
) -> None:
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=directory,
            prefix=f".{os.path.basename(path)}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = handle.name
            json.dump(state.model_dump(), handle, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            try:
                os.unlink(temporary_path)
            except FileNotFoundError:
                pass


def save_raw_store(path: str, raw_store: RawMemoryStoreState) -> None:
    save_store(path, raw_store)


def save_canonical_store(path: str, canonical_store: CanonicalMemoryStoreState) -> None:
    save_store(path, canonical_store)

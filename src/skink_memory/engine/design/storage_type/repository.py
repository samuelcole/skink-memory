import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from skink_memory.engine.heams_api.base import StoreUnreadable
from skink_memory.engine.same_thing import NEWS_ABOUT_META_KEY
from skink_memory.private_files import private_dir, tighten_file

from .canonical_projection import CanonicalMemoryRecord
from .raw_records import RawMemoryRecord
from .store_state import CanonicalMemoryStoreState, RawMemoryStoreState

Record = TypeVar("Record", bound=BaseModel)

# Windows can't replace a file that's open, and a lookup reads while a save
# writes. Held only for the read and the replacement, not for the work around them.
_file_in_use = threading.Lock()


def _unique_keys(pairs):
    # With two records lists the JSON decoder would silently discard the first.
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def load_json_object(path: str) -> Any | None:
    """What the file holds, or None if there's no file."""
    try:
        with _file_in_use, open(path, "r", encoding="utf-8") as handle:
            text = handle.read()
        raw = json.loads(text, object_pairs_hook=_unique_keys)
    except FileNotFoundError as error:
        # A link to nowhere may lead to a disk that isn't connected.
        if os.path.islink(path):
            raise StoreUnreadable(path, error) from error
        return None
    # A ValueError is text that isn't UTF-8 or JSON.
    except (OSError, ValueError, RecursionError) as error:
        raise StoreUnreadable(path, error) from error
    if raw is None:
        raise StoreUnreadable(path, "it isn't a memory store")
    return raw


def _read_records(path: str, items: Any, model: type[Record]) -> list[Record]:
    if not isinstance(items, list):
        raise StoreUnreadable(path, "it has no list of records")
    records = []
    for number, item in enumerate(items, start=1):
        try:
            record = model.model_validate(item)
            # Recall follows these links. An invalid value would make the
            # lookup fail and look like an empty result.
            links = record.metadata.get(NEWS_ABOUT_META_KEY, [])
            if not isinstance(links, list) or not all(isinstance(link, str) for link in links):
                raise StoreUnreadable(path, f"record {number} has invalid memory links")
            records.append(record)
        except ValidationError as error:
            # Pydantic's own message quotes the memory, and this one is printed.
            fields = sorted({".".join(map(str, e["loc"])) or "record" for e in error.errors()})
            raise StoreUnreadable(path, f"record {number} has an unknown form ({', '.join(fields)})") from None
    return records


def _read_schema_version(path: str, raw: Any, supported: int) -> int:
    if not isinstance(raw, dict):
        raise StoreUnreadable(path, "it isn't a memory store")
    version = raw.get("schema_version", supported)
    if type(version) is not int:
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
        ai_history=raw.get("ai_history") is True,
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
    if not isinstance(pending_consolidation_ids, list) or not all(isinstance(item, str) for item in pending_consolidation_ids):
        raise StoreUnreadable(path, "it has an invalid list of pending memories")
    return CanonicalMemoryStoreState(
        schema_version=version,
        ai_history=raw.get("ai_history") is True,
        records=_read_records(path, raw.get("records"), CanonicalMemoryRecord),
        pending_consolidation_ids=pending_consolidation_ids,
    )


def save_store(
    path: str, state: RawMemoryStoreState | CanonicalMemoryStoreState
) -> None:
    directory = os.path.dirname(os.path.abspath(path))
    private_dir(Path(directory))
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
            tighten_file(Path(temporary_path))
            json.dump({**state.model_dump(), "ai_history": True}, handle, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        with _file_in_use:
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

"""A store that's there but can't be read must never be taken for an empty one:
the next save would replace every memory in it."""

from __future__ import annotations

import errno
import json
import os
import subprocess

import pytest
from conftest import SERVER_COMMAND

from skink_memory.engine.design.storage_type import repository
from skink_memory.engine.design.storage_type.canonical_projection import (
    CanonicalMemoryProvenance,
    CanonicalMemoryRecord,
)
from skink_memory.engine.design.storage_type.raw_records import RawMemoryRecord
from skink_memory.engine.design.storage_type.store_state import (
    CanonicalMemoryStoreState,
    RawMemoryStoreState,
)
from skink_memory.engine.milamem import MilaMemConfig, MilaMemMemorySystem

FILES = ("raw.json", "canonical.json")


@pytest.fixture
def store(tmp_path):
    folder = tmp_path / "memory"
    folder.mkdir()
    fact = "The user has a cat."
    repository.save_raw_store(
        str(folder / "raw.json"),
        RawMemoryStoreState(schema_version=1, records=[RawMemoryRecord(id="r", content=fact, sequence=1)]),
    )
    repository.save_canonical_store(
        str(folder / "canonical.json"),
        CanonicalMemoryStoreState(
            schema_version=1,
            records=[
                CanonicalMemoryRecord(
                    id="c", raw_source_id="r", content=fact, sequence=1,
                    provenance=CanonicalMemoryProvenance(raw_record_id="r"),
                )
            ],
        ),
    )
    return folder


def _open(folder):
    return MilaMemMemorySystem(MilaMemConfig(), storage_dir=folder)


def _bytes(folder):
    return {name: (folder / name).read_bytes() for name in FILES}


def _changed(change):
    def spoil(path):
        store = json.loads(path.read_text())
        change(store)
        path.write_text(json.dumps(store))

    return spoil


DAMAGE = {
    "cut short": lambda path: path.write_bytes(path.read_bytes()[:-20]),
    "empty": lambda path: path.write_bytes(b""),
    "not text": lambda path: path.write_bytes(b"\xff\xfe\x00"),
    "not a store": lambda path: path.write_text('"hello"'),
    "no records": _changed(lambda store: store.pop("records")),
    "a record it can't read": _changed(lambda store: store["records"][0].update(content={"text": "hi"})),
    "written by a later version": _changed(lambda store: store.update(schema_version=2)),
}


@pytest.mark.parametrize("name", FILES)
@pytest.mark.parametrize("damage", DAMAGE)
def test_a_damaged_store_is_refused_and_left_alone(store, name, damage):
    DAMAGE[damage](store / name)
    before = _bytes(store)
    with pytest.raises(repository.StoreUnreadable, match=name):
        _open(store)
    assert _bytes(store) == before


@pytest.mark.skipif(os.name == "nt" or getattr(os, "geteuid", lambda: 1)() == 0, reason="needs permissions that bind")
@pytest.mark.parametrize("what", [*FILES, "."])
def test_a_store_without_permission_is_refused(store, what):
    before = _bytes(store)
    mode = (store / what).stat().st_mode
    (store / what).chmod(0)
    try:
        with pytest.raises(repository.StoreUnreadable):
            _open(store)
    finally:
        (store / what).chmod(mode)
    assert _bytes(store) == before


def test_a_link_to_a_missing_file_is_refused(store):
    """For example, a store kept on a disk that isn't connected."""
    path = store / "canonical.json"
    path.unlink()
    try:
        path.symlink_to(store / "elsewhere.json")
    except OSError:
        pytest.skip("can't make links here")
    with pytest.raises(repository.StoreUnreadable):
        _open(store)
    assert path.is_symlink()


@pytest.mark.parametrize("name", FILES)
@pytest.mark.parametrize("save", ["retain", "delete"])
def test_a_read_that_fails_later_saves_nothing(store, monkeypatch, name, save):
    memory = _open(store)
    before = _bytes(store)

    def fail(path, *args, **kwargs):
        if str(path).endswith(os.sep + name):
            raise OSError(errno.EMFILE, "Too many open files")
        return open(path, *args, **kwargs)

    monkeypatch.setattr(repository, "open", fail, raising=False)
    said = memory.retain(content="The user has a dog.", metadata={}) if save == "retain" else memory.delete(query="cat")
    assert _bytes(store) == before
    assert said.startswith("Failed to "), said


def test_a_new_folder_is_an_empty_store(tmp_path):
    assert _open(tmp_path)._load_canonical_store().records == []


def test_the_commands_say_so(store, tmp_path):
    (store / "canonical.json").write_text("{")
    before = _bytes(store)
    facts = tmp_path / "facts.md"
    facts.write_text("- The user has a dog.\n")
    for command in (
        ["--storage", str(store), "--llm", "none"],
        ["export", "--storage", str(store)],
        ["import", str(facts), "--to", "milamem", "--storage", str(store)],
    ):
        ended = subprocess.run(
            [SERVER_COMMAND, *command], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120
        )
        assert ended.returncode == 1 and not ended.stdout, ended
        last = ended.stderr.strip().splitlines()[-1]
        assert last.startswith("skink-memory: ") and "canonical.json" in last, ended.stderr
    assert _bytes(store) == before

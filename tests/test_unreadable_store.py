"""A store that's there but can't be read must never be taken for an empty one:
the next save would replace every memory in it."""

from __future__ import annotations

import errno
import json
import os
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from conftest import SERVER_COMMAND, mcp_client

from skink_memory import cli, importer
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
    config = MilaMemConfig()
    config.dedup_strategy.enabled = False  # No embedding lookup before the raw read.
    return MilaMemMemorySystem(config, storage_dir=folder)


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
    "null": lambda path: path.write_text("null"),
    "records that aren't a list": _changed(lambda store: store.update(records={})),
    "no records": _changed(lambda store: store.pop("records")),
    "a record it can't read": _changed(lambda store: store["records"][0].update(content={"text": "hi"})),
    "duplicate records": lambda path: path.write_bytes(path.read_bytes().rstrip()[:-1] + b',"records":[]}'),
    "duplicate version": lambda path: path.write_bytes(b'{"schema_version":2,' + path.read_bytes().lstrip()[1:]),
    "too deeply nested": lambda path: path.write_bytes(b'[' * 50000 + b']' * 50000),
    "invalid memory links": _changed(lambda data: data["records"][0]["metadata"].update({"skink/news_about": 1})),
    "boolean version": _changed(lambda store: store.update(schema_version=True)),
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
    with pytest.raises(repository.StoreUnreadable, match=name):
        if save == "retain":
            memory.retain(content="The user has a dog.", metadata={})
        else:
            memory.delete(query="cat")
    assert _bytes(store) == before


def test_pending_ids_must_be_text(store):
    _changed(lambda data: data.update(pending_consolidation_ids=[None]))(store / "canonical.json")
    before = _bytes(store)
    with pytest.raises(repository.StoreUnreadable, match="canonical.json"):
        _open(store)
    assert _bytes(store) == before


def test_blank_delete_leaves_both_files_alone(store):
    memory = _open(store)
    (store / "canonical.json").write_text("{")
    before = _bytes(store)
    memory.delete(query=" ")
    assert _bytes(store) == before


def test_consolidation_checks_the_raw_log(store):
    memory = _open(store)
    memory.config.consolidation.enabled = True
    _changed(lambda data: data.update(pending_consolidation_ids=["c"]))(store / "canonical.json")
    (store / "raw.json").write_text("{")
    before = _bytes(store)
    with pytest.raises(repository.StoreUnreadable, match="raw.json"):
        memory.consolidate()
    assert _bytes(store) == before


def test_facts_import_stops_on_a_late_read_failure(store, monkeypatch):
    memory = _open(store)
    monkeypatch.setattr(importer, "build_memory_system", lambda *a, **kw: memory)
    (store / "canonical.json").write_text("{")
    before = _bytes(store)
    with pytest.raises(repository.StoreUnreadable, match="canonical.json"):
        importer.import_to_milamem(["The user has a dog."], store, llm="none", embedding="none")
    assert _bytes(store) == before


@pytest.mark.asyncio
async def test_a_running_server_never_says_there_are_no_memories(store):
    async with mcp_client(backend="milamem", storage=store) as session:
        good = (store / "canonical.json").read_bytes()
        (store / "canonical.json").write_text("{")
        before = _bytes(store)
        for tool, arguments in (
            ("recall", {"query": "cat"}), ("delete", {"query": "cat"}), ("memory_list", {}),
        ):
            answer = await session.call_tool(tool, arguments)
            assert answer.isError and "canonical.json" in answer.content[0].text, (tool, answer)
            assert answer.structuredContent == {"reason": "unreadable"}
        provenance = {"source": "user_turn", "chat_id": "c", "at": "2026-12-25T10:00:00.000Z", "site": None, "fragment": None}
        kept = await session.call_tool("retain", {"content": "The user has a dog."}, meta={"skink/provenance": provenance})
        assert kept.isError and kept.structuredContent == {"reason": "unreadable"}, kept
        assert "canonical.json" in kept.content[0].text
        assert _bytes(store) == before
        # Once it can be read again, so can the memories.
        (store / "canonical.json").write_bytes(good)
        found = await session.call_tool("recall", {"query": "cat"})
        assert "The user has a cat." in found.content[0].text, found


@pytest.mark.asyncio
async def test_a_lookup_notices_a_log_damaged_while_running(store):
    """The app answers after this lookup and saves later. An answer given in
    between would promise to remember what can't be saved."""
    async with mcp_client(backend="milamem", storage=store) as session:
        good = (store / "raw.json").read_bytes()
        (store / "raw.json").write_text("{")
        before = _bytes(store)
        answer = await session.call_tool("recall", {"query": "cat"})
        assert answer.isError and "raw.json" in answer.content[0].text, answer
        assert answer.structuredContent == {"reason": "unreadable"}
        assert _bytes(store) == before
        (store / "raw.json").write_bytes(good)
        found = await session.call_tool("recall", {"query": "cat"})
        assert "The user has a cat." in found.content[0].text, found
        # A missing log is no damage: what canonical.json holds is recalled.
        (store / "raw.json").unlink()
        found = await session.call_tool("recall", {"query": "cat"})
        assert not found.isError and "The user has a cat." in found.content[0].text, found
        assert not (store / "raw.json").exists()


def test_a_lookup_during_saves_finds_no_damage(store):
    memory = _open(store)
    raw, canonical = memory._load_raw_store(), memory._load_canonical_store()
    raw.records += [RawMemoryRecord(id=f"r{n}", content="x" * 200, sequence=n) for n in range(2, 800)]
    done = threading.Event()

    def save():
        while not done.is_set():
            memory._save_raw_store(raw)
            memory._save_canonical_store(canonical)

    with ThreadPoolExecutor(1) as saver:
        saving = saver.submit(save)
        try:
            for _ in range(200):
                assert [text for text, _ in memory.recall_scored("cat")]
        finally:
            done.set()
        saving.result()


def test_a_server_refuses_before_it_loads_its_model(store, monkeypatch, capsys):
    (store / "raw.json").write_text("{")
    monkeypatch.setattr(cli, "load_model", lambda **_: pytest.fail("it loaded the model first"))
    with pytest.raises(SystemExit) as refused:
        cli.main(["--storage", str(store), "--llm", "none"])
    assert refused.value.code == 3 and "raw.json" in capsys.readouterr().err


def test_a_new_folder_is_an_empty_store(tmp_path):
    assert _open(tmp_path)._load_canonical_store().records == []


@pytest.mark.skipif(os.name == "nt" or getattr(os, "geteuid", lambda: 1)() == 0, reason="needs permissions that bind")
@pytest.mark.parametrize("command", ["export", "import"])
@pytest.mark.parametrize("parent", [False, True])
def test_commands_check_before_locking(store, tmp_path, command, parent, capsys):
    facts = tmp_path / "facts.md"
    facts.write_text("The user has a dog.")
    args = ["export"] if command == "export" else ["import", str(facts), "--to", "milamem"]
    blocked = store.parent if parent else store
    if parent:
        # The import source must remain accessible outside the blocked folder.
        blocked = tmp_path / "blocked"
        blocked.mkdir()
        store = store.rename(blocked / "memory")
    mode = blocked.stat().st_mode
    blocked.chmod(0)
    try:
        with pytest.raises(SystemExit) as refused:
            cli.main([*args, "--storage", str(store)])
    finally:
        blocked.chmod(mode)
    assert refused.value.code == 3 and "raw.json" in capsys.readouterr().err


@pytest.mark.skipif(os.name == "nt" or getattr(os, "geteuid", lambda: 1)() == 0, reason="needs permissions that bind")
@pytest.mark.parametrize("name", FILES)
def test_refusal_tightens_permissions_without_rewriting(store, name):
    store.chmod(0o755)
    before = _bytes(store)
    files = [store / file for file in FILES]
    original = [(p.stat().st_ino, p.stat().st_mtime_ns) for p in files]
    for path in files:
        path.chmod(0o004 if path.name == name else 0o644)
    try:
        with pytest.raises(SystemExit) as refused:
            cli.main(["export", "--storage", str(store)])
        assert refused.value.code == 3
        assert all(not p.stat().st_mode & 0o077 for p in [store, *files])
    finally:
        (store / name).chmod(0o600)
    assert _bytes(store) == before
    assert [(p.stat().st_ino, p.stat().st_mtime_ns) for p in files] == original
    assert set(store.iterdir()) == set(files)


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
        assert ended.returncode == 3 and not ended.stdout, ended
        last = ended.stderr.strip().splitlines()[-1]
        assert last.startswith("skink-memory: ") and "canonical.json" in last, ended.stderr
    assert _bytes(store) == before

"""Only the account that owns a memory store can read it: the folder, every file
with the person's words or the sites they use, and an export of them."""

from __future__ import annotations

import os
import stat
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from conftest import SERVER_COMMAND
from skink_memory.agent_maps import AgentMapStore, SiteToolStore
from skink_memory.backends import build_memory_system
from skink_memory.importer import import_to_goose
from skink_memory.cli import run_export
from skink_memory.omp_exchange import export_bundle
from skink_memory.omp_runtime import OmpRuntime

EMBEDDING = "st:all-MiniLM-L6-v2"
FACT = "My dog is called Biscuit."
PROVENANCE = {"source": "agent_saved", "chat_id": "c", "at": "2026-12-25T10:00:00.000Z"}

pytestmark = pytest.mark.skipif(os.name == "nt", reason="Windows has access lists, not these permissions")


@pytest.fixture(autouse=True)
def usual_permissions():
    """What most systems give a new file: everyone may read it."""
    before = os.umask(0o022)
    yield
    os.umask(before)


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.lstat().st_mode)


def _open_to_others(top: Path) -> list[str]:
    """What another account could get at, if it could reach `top`."""
    paths = [top, *(p for p in top.rglob("*") if "models" not in p.relative_to(top).parts)]
    return [f"{p.relative_to(top)} {_mode(p):o}" for p in paths if not p.is_symlink() and _mode(p) & 0o077]


def _fill(storage: Path) -> None:
    """Has the store write every kind of file it keeps."""
    memory = build_memory_system("milamem", storage_dir=storage, llm="none", embedding=EMBEDDING)
    memory.retain(content=FACT, metadata={})
    memory.recall("dog")
    export_bundle(storage)
    OmpRuntime(storage, memory).forget({"identifier": "nothing", "reason": "user_request", "idempotency_key": "k"})
    for store, name in ((AgentMapStore(storage), None), (SiteToolStore(storage), "search")):
        store._write({"identifier": "i", "origin": "https://shop.example", "revisions": [], **({"name": name} if name else {})})


def _files(storage: Path) -> set[str]:
    return {p.name for p in storage.iterdir()}


KEPT = {"raw.json", "canonical.json", "canonical.embeddings.json", "agent-maps", "site-tools"}


def test_everything_a_store_writes_is_its_owners_alone(tmp_path):
    storage = tmp_path / "store"
    _fill(storage)
    assert KEPT < _files(storage) and FACT in (storage / "canonical.embeddings.json").read_text()
    assert _open_to_others(storage) == []


def test_no_file_is_ever_open_to_others_even_for_a_moment(tmp_path):
    """Every file and folder is private from the call that makes it, before a
    word is in it: what's created is looked at right then, not at the end."""
    storage, seen = tmp_path / "store", []

    def watch(event, args):
        if threading.current_thread() is not threading.main_thread() or not watching:
            return
        if event == "open" and isinstance(args[0], str) and args[0].startswith(str(tmp_path)):
            before.append(args[0])
        if event in ("os.chmod", "shutil.move"):
            seen.append((event, str(args[0])))
        for path in before:
            if os.path.lexists(path) and "/models" not in path and _mode(Path(path)) & 0o077:
                seen.append(("readable", path))

    before, watching = [], True
    sys.addaudithook(watch)
    try:
        _fill(storage)
        run_export(["--storage", str(storage), "--out", str(tmp_path / "export.json")])
        run_export(["--storage", str(storage), "--bundle", str(tmp_path / "bundle")])
    finally:
        watching = False
    assert before and seen == []


def test_an_older_store_is_tightened_when_it_opens(tmp_path):
    storage = tmp_path / "store"
    _fill(storage)
    (storage / "notes.txt").write_text("not one of ours")
    (storage / "agent-maps" / "notes.tmp").write_text("nor this")
    (storage / "agent-maps" / f"{'a' * 32}.tmp").write_text("left by an earlier version")
    kept = {p: p.read_bytes() for p in storage.rglob("*.json")}
    for path in [storage, *storage.rglob("*")]:
        path.chmod(0o755 if path.is_dir() else 0o644)
    # The export opens it too, here by another name, and changes nothing else.
    (tmp_path / "link").symlink_to(storage)
    subprocess.run([SERVER_COMMAND, "export", "--storage", tmp_path / "link", "--out", tmp_path / "out.json"], check=True)
    assert sorted(_open_to_others(storage)) == ["agent-maps/notes.tmp 644", "notes.txt 644"]
    assert {p: p.read_bytes() for p in kept} == kept


def test_a_folder_that_cannot_be_read_stops_nothing(tmp_path, capsys):
    from skink_memory.private_files import open_storage

    storage = tmp_path / "store"
    (storage / "agent-maps").mkdir(parents=True)
    (storage / "canonical.embeddings.json").write_text("{}")
    storage.chmod(0o755)
    (storage / "agent-maps").chmod(0)
    try:
        open_storage(storage)
    finally:
        (storage / "agent-maps").chmod(0o700)
    assert _mode(storage) == 0o700 and "agent-maps" in capsys.readouterr().err


@pytest.mark.parametrize("there", [[], ["raw.json"], ["raw.json", "canonical.json"], ["photo.jpg", "writer.lock", "skink-origin"]])
def test_a_folder_that_is_no_store_keeps_its_permissions(tmp_path, there):
    from skink_memory.private_files import open_storage

    folder = tmp_path / "shared"
    folder.mkdir()
    for name in there:
        (folder / name).write_text("{}")
    open_storage(folder)
    assert _mode(folder) == 0o755 and all(_mode(folder / name) == 0o644 for name in there)


@pytest.mark.parametrize("folder", ["agent-maps", "site-tools"])
def test_a_store_with_only_maps_is_tightened(tmp_path, folder):
    from skink_memory.private_files import open_storage

    (tmp_path / "store" / folder).mkdir(parents=True)
    (tmp_path / "store" / folder / f"{'a' * 32}.json").write_text("{}")
    open_storage(tmp_path / "store")
    assert _open_to_others(tmp_path / "store") == []


def test_a_disk_that_ignores_permissions_is_named(tmp_path, monkeypatch, capsys):
    from skink_memory.private_files import open_storage

    (tmp_path / "canonical.embeddings.json").write_text("{}")
    monkeypatch.setattr(Path, "chmod", lambda *_, **__: None)
    open_storage(tmp_path)
    assert "canonical.embeddings.json" in capsys.readouterr().err


def test_creation_modes_ignored_by_the_disk_are_reported(tmp_path, monkeypatch, capsys):
    from skink_memory.private_files import write_private

    # Simulate a filesystem that always reports access for others.
    original = Path.lstat
    def public(path):
        info = original(path)
        return os.stat_result((info.st_mode | 0o044, *info[1:]))

    monkeypatch.setattr(Path, "lstat", public)
    write_private(tmp_path / "new" / "backup.json", "{}")
    warnings = capsys.readouterr().err
    assert "new:" in warnings and ".backup.json." in warnings


@pytest.mark.parametrize("name", ["raw.json", "canonical.json"])
def test_a_single_store_file_is_recognized_by_its_records(tmp_path, name):
    from skink_memory.private_files import open_storage

    storage = tmp_path / "store"
    _fill(storage)
    single = tmp_path / "single"
    single.mkdir()
    (single / name).write_bytes((storage / name).read_bytes())
    open_storage(single)
    assert _open_to_others(single) == []


def test_an_empty_versioned_store_is_still_recognized(tmp_path):
    from skink_memory.private_files import open_storage

    folder = tmp_path / "empty"
    folder.mkdir()
    (folder / "raw.json").write_text('{"schema_version":1,"records":[]}')
    open_storage(folder)
    assert _open_to_others(folder) == []


def test_a_legacy_raw_array_is_a_store(tmp_path):
    from skink_memory.private_files import open_storage

    folder = tmp_path / "legacy"
    folder.mkdir()
    raw = folder / "raw.json"
    history = '[{"id":"raw-1","content":"Existing fact","sequence":1}]'
    raw.write_text(history)
    open_storage(folder)
    assert _open_to_others(folder) == [] and raw.read_text() == history


def test_restored_write_temporaries_are_private(tmp_path):
    from skink_memory.private_files import open_storage

    storage = tmp_path / "store"
    storage.mkdir()
    (storage / "canonical.embeddings.json").write_text("{}")
    for name in ("raw.json", "canonical.json", "canonical.embeddings.json", "omp-idempotency.json"):
        (storage / f".{name}.ab_cd123.tmp").write_text(FACT)
    open_storage(storage)
    assert _open_to_others(storage) == []


def test_directories_named_like_store_files_are_not_stores(tmp_path):
    from skink_memory.private_files import open_storage

    folder = tmp_path / "shared"
    marker = folder / "canonical.embeddings.json"
    marker.mkdir(parents=True)
    open_storage(folder)
    assert _mode(folder) == _mode(marker) == 0o755


def test_windows_append_skips_posix_modes(tmp_path, monkeypatch, capsys):
    from unittest.mock import Mock
    from skink_memory import private_files

    target = tmp_path / "skink-import.txt"
    target.write_text("old")
    platform = Mock(wraps=os)
    platform.name = "nt"
    monkeypatch.setattr(private_files, "os", platform)
    private_files.append_private(target, "new")
    assert _mode(target) == 0o644 and not capsys.readouterr().err


def test_tightening_never_follows_a_link_out_of_the_store(tmp_path):
    storage, elsewhere = tmp_path / "store", tmp_path / "elsewhere.json"
    _fill(storage)
    elsewhere.write_bytes((storage / "raw.json").read_bytes())
    elsewhere.chmod(0o644)
    (storage / "raw.json").unlink()
    (storage / "raw.json").symlink_to(elsewhere)
    maps = tmp_path / "maps"
    (storage / "agent-maps").rename(maps)
    (storage / "agent-maps").symlink_to(maps)
    for path in (maps, *maps.iterdir()):
        path.chmod(0o755 if path.is_dir() else 0o644)
    build_memory_system("milamem", storage_dir=storage, llm="none", embedding=EMBEDDING)
    assert _mode(elsewhere) == 0o644 and len(_open_to_others(maps)) == 2


@pytest.mark.parametrize("already", [False, True])
def test_an_export_is_its_owners_alone(tmp_path, already):
    storage, out, bundle = tmp_path / "store", tmp_path / "export.json", tmp_path / "bundle"
    _fill(storage)
    if already:  # an export from before, that everyone can read
        out.write_text("{}")
        bundle.mkdir()
        for name in ("manifest.json", "memories.jsonl", "tombstones.jsonl"):
            (bundle / name).write_text("")
    subprocess.run([SERVER_COMMAND, "export", "--storage", storage, "--out", out], check=True)
    subprocess.run([SERVER_COMMAND, "export", "--storage", storage, "--bundle", bundle], check=True)
    assert FACT in out.read_text() and FACT in (bundle / "memories.jsonl").read_text()
    # A folder that was there is the person's own, so only its files change.
    assert [_mode(p) for p in (out, *bundle.iterdir())] == [0o600] * 4
    assert _mode(bundle) == (0o755 if already else 0o700)


def test_an_export_can_still_go_through_a_link_or_to_a_device(tmp_path):
    storage, real, link = tmp_path / "store", tmp_path / "real.json", tmp_path / "link.json"
    _fill(storage)
    real.write_text("{}")
    link.symlink_to(real)
    subprocess.run([SERVER_COMMAND, "export", "--storage", storage, "--out", link], check=True)
    assert link.is_symlink() and FACT in real.read_text() and _mode(real) == 0o600
    piped = subprocess.run([SERVER_COMMAND, "export", "--storage", storage, "--out", "/dev/stdout"], check=True, capture_output=True, text=True)
    assert FACT in piped.stdout
    lost = tmp_path / "nowhere" / "export.json"
    refused = subprocess.run([SERVER_COMMAND, "export", "--storage", storage, "--out", lost], capture_output=True, text=True)
    assert refused.returncode == 2 and "there is no folder" in refused.stderr and "Traceback" not in refused.stderr
    assert not lost.parent.exists()


def test_facts_moved_to_goose_are_its_owners_alone(tmp_path):
    folder = tmp_path / "goose"
    import_to_goose([FACT], folder)
    assert _open_to_others(folder) == []
    (folder / "skink-import.txt").chmod(0o644)
    import_to_goose(["My cat is called Mochi."], folder)
    assert _open_to_others(folder) == [] and FACT in (folder / "skink-import.txt").read_text()
    elsewhere = (folder / "skink-import.txt").rename(tmp_path / "elsewhere.txt")
    elsewhere.chmod(0o644)
    (folder / "skink-import.txt").symlink_to(elsewhere)
    import_to_goose(["My fish is called Bob."], folder)
    assert _mode(elsewhere) == 0o600 and "Bob" in elsewhere.read_text()


def test_a_failed_write_leaves_the_old_file_and_nothing_else(tmp_path, monkeypatch):
    from skink_memory.private_files import write_private

    path = tmp_path / "a.json"
    write_private(path, "old")
    monkeypatch.setattr(os, "replace", lambda *_: (_ for _ in ()).throw(OSError("full")))
    with pytest.raises(OSError):
        write_private(path, "new")
    assert path.read_text() == "old" and _files(tmp_path) == {"a.json"}

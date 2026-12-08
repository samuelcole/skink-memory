"""Conformance with Open Memory Protocol SPEC.md v0.6.1: required `rev`,
RFC 9562 identifiers, the inline and bundle forms, and the `tombstones`
list. Foreign tombstones are sealed: the text stays on disk, but nothing
recall, lookup or export reaches carries it."""

from __future__ import annotations

import io
import json
import subprocess
import tarfile
import zipfile
from pathlib import Path

from conftest import SERVER_COMMAND, mcp_client
from omp_validate import validate_export
from skink_memory.backends import build_memory_system
from skink_memory.omp_exchange import export_bundle, import_bundle, read_bundle, write_bundle_dir
from skink_memory.provenance import PROVENANCE_META_KEY

EMBEDDING = "st:all-MiniLM-L6-v2"
FOREIGN = "store:6f1c2a9e-4b7d-4e2a-9c1f-3d8e5a7b0c42"


def _provenance() -> dict:
    return {
        PROVENANCE_META_KEY: {
            "source": "user_turn",
            "chat_id": "chat-1",
            "at": "2026-12-06T10:00:00+00:00",
            "site": None,
            "fragment": None,
        }
    }


def _memory(storage: Path):
    return build_memory_system("milamem", storage_dir=storage, llm="none", embedding=EMBEDDING)


def _v061(memories: list[dict], tombstones: list[dict] | None = None, **manifest) -> dict:
    return {
        "protocol_version": "0.6.1",
        "origin": FOREIGN,
        "exported_at": "2026-12-03T18:00:00Z",
        "selection": "snapshot",
        "intent": "copy",
        **manifest,
        "tombstones": tombstones or [],
        "memories": memories,
    }


def _obj(identifier: str, rev: str, body: str, **extra) -> dict:
    return {
        "identifier": identifier,
        "rev": rev,
        "media_type": "text/plain",
        "created_at": "2026-11-01T00:00:00Z",
        "body": body,
        **extra,
    }


ID_A = "9b2e7c14-3f6a-4d1e-8a5b-2c7f9e0d4b31"
ID_B = "4f1a0d22-8c3b-4e91-a210-7d6e5c4b3a29"


async def _recall(storage: Path, query: str) -> list[str]:
    async with mcp_client(backend="milamem", storage=storage) as session:
        result = await session.call_tool("recall", {"query": query, "top_k": 10})
        return [m["content"] for m in result.structuredContent["memories"]]


def test_a_native_export_validates(tmp_path):
    storage = tmp_path / "s"
    memory = _memory(storage)
    memory.retain(content="The user prefers dark mode.", metadata=_provenance())
    memory.retain(content="The user lives in Montreal.", metadata=_provenance())
    memory.delete("The user lives in Montreal.")

    export = export_bundle(storage)
    assert validate_export(export) == []
    revs = [m["rev"] for m in export["memories"]]
    assert len(set(revs)) == len(revs)
    assert export_bundle(storage)["memories"] == export["memories"], "rev is stable across exports"


def test_imported_and_restored_exports_still_validate(tmp_path):
    storage = tmp_path / "s"
    _memory(storage).retain(content="The user likes jazz.", metadata=_provenance())
    restored = tmp_path / "r"
    import_bundle(export_bundle(storage), restored)
    assert validate_export(export_bundle(restored)) == []

    foreign = tmp_path / "f"
    import_bundle(_v061([_obj(ID_A, "a41c9d02", "The user is a nurse.")]), foreign)
    exported = export_bundle(foreign)
    assert validate_export(exported) == []
    assert exported["memories"][0]["rev"] == "a41c9d02", "an imported rev is kept verbatim"


def test_a_v061_inline_export_imports(tmp_path):
    storage = tmp_path / "s"
    receipt = import_bundle(_v061([_obj(ID_A, "a41c9d02", "The user's sister is called Ana.")]), storage)
    assert [e["outcome"] for e in receipt] == ["accepted"]
    assert import_bundle(_v061([_obj(ID_A, "a41c9d02", "The user's sister is called Ana.")]), storage)[0]["outcome"] == "unchanged"


def test_a_rev_is_minted_on_import_when_the_exporter_has_none(tmp_path):
    storage = tmp_path / "s"
    obj = _obj(ID_A, "x", "The user drinks oat milk.")
    del obj["rev"]
    import_bundle(_v061([obj]), storage)
    exported = export_bundle(storage)["memories"][0]
    assert isinstance(exported["rev"], str) and exported["rev"]
    assert import_bundle(export_bundle(storage), storage)[0]["outcome"] == "unchanged"


async def test_a_tombstones_list_is_honoured_and_sealed_not_erased(tmp_path):
    storage = tmp_path / "s"
    secret = "The user's old phone number is 555-0100."
    import_bundle(_v061([_obj(ID_A, "a41c9d02", secret), _obj(ID_B, "b1", "The user likes tea.")]), storage)

    tombstone = {"identifier": ID_A, "forgotten_at": "2026-12-04T00:00:00Z", "reason": "user_request"}
    receipt = import_bundle(_v061([], [tombstone]), storage)
    assert [e["outcome"] for e in receipt] == ["forgotten"]

    assert "555-0100" in (storage / "canonical.json").read_text(), "sealed, not erased"
    export = export_bundle(storage)
    assert "555-0100" not in json.dumps(export)
    assert export["tombstones"] == [{"identifier": ID_A, "origin": FOREIGN, "forgotten_at": "2026-12-04T00:00:00Z", "reason": "user_request"}]
    assert validate_export(export) == []
    assert secret not in await _recall(storage, "phone number")

    older_copy = _v061([_obj(ID_A, "a41c9d02", secret)])
    assert import_bundle(older_copy, storage)[0]["outcome"] == "omitted"
    assert secret not in await _recall(storage, "phone number")


def test_tombstones_are_applied_before_memories_in_the_same_export(tmp_path):
    storage = tmp_path / "s"
    export = _v061([_obj(ID_A, "a41c9d02", "The user's PIN hint is 'blue'.")], [{"identifier": ID_A}])
    outcomes = [e["outcome"] for e in import_bundle(export, storage)]
    assert outcomes == ["accepted", "omitted"]
    assert "blue" not in json.dumps(export_bundle(storage))


def test_a_rev_tombstone_covers_only_that_revision(tmp_path):
    storage = tmp_path / "s"
    import_bundle(_v061([_obj(ID_A, "r1", "The user's team is Platform.")]), storage)
    import_bundle(_v061([], [{"identifier": ID_A, "rev": "other"}]), storage)
    assert "Platform" in json.dumps(export_bundle(storage)["memories"])
    import_bundle(_v061([], [{"identifier": ID_A, "rev": "r1"}]), storage)
    export = export_bundle(storage)
    assert "Platform" not in json.dumps(export)
    assert {"identifier": ID_A, "rev": "r1", "origin": FOREIGN} in export["tombstones"]


def test_legacy_tombstones_already_in_a_store_export_as_v061_records(tmp_path):
    storage = tmp_path / "s"
    legacy = {
        "manifest": {"protocol_version": "0.6", "origin": FOREIGN, "exported_at": "2026-12-01T00:00:00Z", "intent": "copy"},
        "memories": [{"identifier": "m-8", "tombstone": True, "media_type": "text/plain", "body": "", "forgotten_at": "2026-12-02T00:00:00Z"}],
    }
    import_bundle(legacy, storage)
    export = export_bundle(storage)
    assert export["memories"] == []
    assert export["tombstones"] == [{"identifier": "m-8", "origin": FOREIGN, "forgotten_at": "2026-12-02T00:00:00Z"}]


def test_a_store_holding_revisions_exports_history(tmp_path):
    storage = tmp_path / "s"
    r1 = _obj(ID_A, "r1", "Status updates are due Tuesdays.")
    r2 = _obj(ID_A, "r2", "Status updates are due Fridays.", ancestors=["r1"], links=[{"rel": "supersedes", "target": ID_A, "rev": "r1"}])
    receipt = import_bundle(_v061([r1, r2], selection="history"), storage)
    assert [e["outcome"] for e in receipt] == ["accepted", "accepted"]
    export = export_bundle(storage)
    assert export["selection"] == "history"
    assert validate_export(export) == []
    assert sorted(m["rev"] for m in export["memories"]) == ["r1", "r2"]


async def test_the_newest_revision_is_the_one_recalled(tmp_path):
    storage = tmp_path / "s"
    r1 = _obj(ID_A, "r1", "Status updates are due Tuesdays.")
    r2 = _obj(ID_A, "r2", "Status updates are due Fridays.", links=[{"rel": "supersedes", "target": ID_A, "rev": "r1"}])
    import_bundle(_v061([r2, r1], selection="history"), storage)
    recalled = await _recall(storage, "when are status updates due")
    assert "Status updates are due Fridays." in recalled
    assert "Status updates are due Tuesdays." not in recalled


async def test_concurrent_revisions_both_stay(tmp_path):
    storage = tmp_path / "s"
    import_bundle(_v061([_obj(ID_A, "r2a", "n=398 after exclusions."), _obj(ID_A, "r2b", "n=412, two sites.")], selection="history"), storage)
    recalled = await _recall(storage, "sample size n")
    assert "n=398 after exclusions." in recalled and "n=412, two sites." in recalled


def test_bundle_directory_tar_and_zip_import(tmp_path):
    source = tmp_path / "s"
    _memory(source).retain(content="The user is learning Portuguese.", metadata=_provenance())
    directory = tmp_path / "bundle"
    write_bundle_dir(export_bundle(source), directory)

    manifest = json.loads((directory / "manifest.json").read_text())
    assert "memories" not in manifest and "tombstones" not in manifest
    assert {f["kind"] for f in manifest["files"]} == {"memories", "tombstones"}
    assert all(f["checksum"].startswith("sha256:") for f in manifest["files"])

    tar_path = tmp_path / "bundle.tar"
    with tarfile.open(tar_path, "w") as tar:
        tar.add(directory, arcname="export")
    zip_path = tmp_path / "bundle.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        for path in directory.iterdir():
            archive.write(path, path.name)

    for form in (directory, tar_path, zip_path):
        target = tmp_path / f"t-{form.name}"
        receipt = import_bundle(read_bundle(form), target)
        assert [e["outcome"] for e in receipt] == ["accepted"], form


def test_a_bundle_whose_file_fails_its_checksum_is_refused(tmp_path):
    from skink_memory.omp_exchange import BundleError

    source = tmp_path / "s"
    _memory(source).retain(content="The user is learning Portuguese.", metadata=_provenance())
    directory = tmp_path / "bundle"
    write_bundle_dir(export_bundle(source), directory)
    (directory / "memories.jsonl").write_text((directory / "memories.jsonl").read_text().replace("Portuguese", "Klingon"))
    try:
        read_bundle(directory)
    except BundleError as error:
        assert "checksum" in str(error)
    else:
        raise AssertionError("a tampered record file was read")


def test_an_archive_cannot_write_outside_where_it_is_read(tmp_path):
    from skink_memory.omp_exchange import BundleError

    evil = tmp_path / "evil.tar"
    payload = b'{"identifier": "x"}\n'
    with tarfile.open(evil, "w") as tar:
        info = tarfile.TarInfo("../../escaped.jsonl")
        info.size = len(payload)
        tar.addfile(info, io.BytesIO(payload))
        manifest = json.dumps(_v061([]) | {"files": [{"path": "../../escaped.jsonl", "kind": "memories", "count": 1}]}).encode()
        info = tarfile.TarInfo("manifest.json")
        info.size = len(manifest)
        tar.addfile(info, io.BytesIO(manifest))
    try:
        read_bundle(evil)
    except BundleError:
        pass
    else:
        raise AssertionError("a path outside the bundle was accepted")
    assert not (tmp_path.parent / "escaped.jsonl").exists()


def test_cli_exports_a_bundle_directory_and_imports_it(tmp_path):
    source = tmp_path / "s"
    _memory(source).retain(content="The user is learning Portuguese.", metadata=_provenance())
    directory = tmp_path / "bundle"
    subprocess.run([SERVER_COMMAND, "export", "--storage", str(source), "--bundle", str(directory)], check=True)
    result = subprocess.run(
        [SERVER_COMMAND, "import", str(directory), "--format", "omp", "--to", "milamem", "--storage", str(tmp_path / "t")],
        check=True,
        capture_output=True,
        text=True,
    )
    assert [json.loads(line)["outcome"] for line in result.stdout.splitlines()] == ["accepted"]

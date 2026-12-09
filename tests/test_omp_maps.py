"""Learned agent maps travel in the same OMP bundle as memories."""

from __future__ import annotations

import copy
import json
import subprocess
from pathlib import Path

from conftest import SERVER_COMMAND, mcp_client
from skink_memory.agent_maps import AgentMapStore
from skink_memory.backends import build_memory_system
from skink_memory.omp_exchange import export_bundle, import_bundle
from skink_memory.provenance import PROVENANCE_META_KEY

EMBEDDING = "st:all-MiniLM-L6-v2"
SHOP = "https://shop.example"
NEWS = "https://news.example"


def _provenance(chat_id: str = "chat-1", source: str = "app_learned") -> dict:
    return {"source": source, "chat_id": chat_id, "at": "2026-12-06T10:00:00+00:00"}


def _map(title: str = "Events", seen: int = 2) -> dict:
    return {
        "version": 1,
        "sections": [
            {"id": "events", "title": title, "url": "/events", "x-skink": {"source": "learned", "at": 1}}
        ],
        "workflows": [
            {
                "id": "find-events",
                "title": "Find events",
                "steps": [{"do": "click", "name": "Events", "x-skink": {"source": "learned", "at": 1, "seen": seen}}],
                "x-skink": {"source": "learned", "at": 1},
            }
        ],
    }


def _map_objects(bundle: dict) -> list[dict]:
    return [obj for obj in bundle["memories"] if obj.get("skink.kind") == "agent_map"]


def _record(storage: Path, origin: str) -> dict:
    store = AgentMapStore(storage)
    return json.loads(store._path(origin).read_text())


def _learn_twice(storage: Path) -> AgentMapStore:
    store = AgentMapStore(storage)
    store.put(SHOP, _map("Events"), _provenance("chat-1"))
    store.put(SHOP, _map("What's on"), _provenance("chat-2"))
    return store


def _with_a_memory(storage: Path) -> None:
    memory = build_memory_system("milamem", storage_dir=storage, llm="none", embedding=EMBEDDING)
    memory.retain(content="I prefer aisle seats.", metadata={PROVENANCE_META_KEY: {
        "source": "user_turn", "chat_id": "chat-1", "at": "2026-12-06T10:00:00+00:00", "site": None, "fragment": None,
    }})


def _without_import_trace(revision: dict) -> dict:
    return {k: v for k, v in revision.items() if k != "imported"}


def test_a_site_learned_twice_exports_as_one_map_with_a_supersedes_link(tmp_path):
    _learn_twice(tmp_path)
    objects = _map_objects(export_bundle(tmp_path))

    assert len(objects) == 2
    first, second = objects
    assert first["skink.map_identifier"] == second["skink.map_identifier"]
    assert second["links"] == [{"target": first["identifier"], "rel": "supersedes"}]
    assert "links" not in first
    for obj, chat_id in ((first, "chat-1"), (second, "chat-2")):
        assert obj["media_type"] == "application/json"
        assert obj["skink.origin"] == SHOP
        assert obj["skink.provenance"] == _provenance(chat_id)
        assert "path" not in obj
    assert json.loads(second["body"]) == _map("What's on")


def test_export_lists_the_json_media_type_only_when_there_are_maps(tmp_path):
    assert "application/json" not in export_bundle(tmp_path / "empty")["media_types"]
    _learn_twice(tmp_path / "maps")
    assert "application/json" in export_bundle(tmp_path / "maps")["media_types"]


def test_a_learned_map_comes_back_unchanged_and_as_your_own(tmp_path):
    source, target = tmp_path / "a", tmp_path / "b"
    _learn_twice(source)
    receipt = import_bundle(export_bundle(source), target, embedding=EMBEDDING)

    assert [entry["outcome"] for entry in receipt] == ["accepted", "accepted"]
    assert AgentMapStore(target).get(SHOP) == AgentMapStore(source).get(SHOP)
    restored = _record(target, SHOP)
    original = _record(source, SHOP)
    assert restored["identifier"] == original["identifier"]
    assert [_without_import_trace(r) for r in restored["revisions"]] == original["revisions"]
    assert restored["revisions"][-1]["provenance"]["source"] == "app_learned"


def test_reexport_after_a_restore_carries_the_same_maps(tmp_path):
    source, target = tmp_path / "a", tmp_path / "b"
    _learn_twice(source)
    exported = _map_objects(export_bundle(source))
    import_bundle(export_bundle(source), target, embedding=EMBEDDING)
    reexported = _map_objects(export_bundle(target))
    assert len(reexported) == 2

    for before, after in zip(exported, reexported, strict=True):
        after = {k: v for k, v in after.items() if k not in ("origin", "provenance")}
        assert after == {k: v for k, v in before.items() if k != "provenance"}


def test_importing_your_own_export_again_changes_nothing(tmp_path):
    _learn_twice(tmp_path)
    before = _record(tmp_path, SHOP)
    receipt = import_bundle(export_bundle(tmp_path), tmp_path, embedding=EMBEDDING)

    assert [e["outcome"] for e in receipt if e.get("kind") == "agent_map"] == ["unchanged", "unchanged"]
    assert _record(tmp_path, SHOP) == before


def test_a_site_with_a_map_here_keeps_it_and_reports_a_conflict(tmp_path):
    source, target = tmp_path / "a", tmp_path / "b"
    _learn_twice(source)
    AgentMapStore(target).put(SHOP, _map("Mine"), _provenance("chat-9"))
    before = _record(target, SHOP)

    receipt = import_bundle(export_bundle(source), target, embedding=EMBEDDING)

    assert [entry["outcome"] for entry in receipt] == ["conflict", "conflict"]
    assert _record(target, SHOP) == before


def test_maps_from_another_store_arrive_as_community(tmp_path):
    source, target = tmp_path / "a", tmp_path / "b"
    _learn_twice(source)
    AgentMapStore(target).put(NEWS, _map("Headlines"), _provenance("chat-9"))

    receipt = import_bundle(export_bundle(source), target, embedding=EMBEDDING)

    assert [entry["outcome"] for entry in receipt] == ["accepted", "accepted"]
    current = AgentMapStore(target).get(SHOP)
    assert current["provenance"]["source"] == "community"
    body = current["body"]
    assert body["sections"][0]["x-skink"]["source"] == "community"
    assert body["workflows"][0]["x-skink"]["source"] == "community"
    assert "seen" not in body["workflows"][0]["steps"][0]["x-skink"]
    kept = _record(target, SHOP)["revisions"][-1]["imported"]["object"]
    assert kept["skink.provenance"]["source"] == "app_learned"


def test_maps_from_another_store_are_community_when_only_memories_are_here(tmp_path):
    source, target = tmp_path / "a", tmp_path / "b"
    _learn_twice(source)
    _with_a_memory(target)

    import_bundle(export_bundle(source), target, embedding=EMBEDDING)

    assert AgentMapStore(target).get(SHOP)["provenance"]["source"] == "community"


async def test_an_imported_map_never_appears_in_recall(tmp_path):
    source, target = tmp_path / "a", tmp_path / "b"
    _with_a_memory(source)
    AgentMapStore(source).put(SHOP, _map("Zanzibar ticket counter"), _provenance())

    import_bundle(export_bundle(source), target, embedding=EMBEDDING)

    assert "Zanzibar" not in (target / "canonical.json").read_text()
    assert "Zanzibar" not in (target / "raw.json").read_text()
    async with mcp_client(backend="milamem", storage=target, embedding=EMBEDDING) as session:
        result = await session.call_tool("recall", {"query": "Zanzibar ticket counter", "top_k": 10})
        memories = result.structuredContent["memories"]
    assert memories
    assert all("Zanzibar" not in json.dumps(m) for m in memories)


def test_a_deleted_map_travels_with_valid_until_and_stays_deleted(tmp_path):
    source, target = tmp_path / "a", tmp_path / "b"
    store = _learn_twice(source)
    store.delete(SHOP)

    objects = _map_objects(export_bundle(source))
    assert "valid_until" in objects[-1]
    assert "valid_until" not in objects[0]

    import_bundle(export_bundle(source), target, embedding=EMBEDDING)
    assert AgentMapStore(target).get(SHOP) is None
    assert _record(target, SHOP)["revisions"][-1]["valid_until"] == _record(source, SHOP)["revisions"][-1]["valid_until"]


def test_a_map_deleted_after_a_restore_exports_as_deleted(tmp_path):
    source, target = tmp_path / "a", tmp_path / "b"
    _learn_twice(source)
    import_bundle(export_bundle(source), target, embedding=EMBEDDING)
    AgentMapStore(target).delete(SHOP)

    assert "valid_until" in _map_objects(export_bundle(target))[-1]


def test_a_map_claiming_this_store_that_it_never_made_is_rejected(tmp_path):
    source, target = tmp_path / "a", tmp_path / "b"
    _learn_twice(source)
    AgentMapStore(target).put(NEWS, _map("Headlines"), _provenance())
    bundle = export_bundle(source)
    bundle["origin"] = export_bundle(target)["origin"]

    receipt = import_bundle(bundle, target, embedding=EMBEDDING)

    assert {entry["outcome"] for entry in receipt} == {"rejected"}
    assert AgentMapStore(target).get(SHOP) is None


def test_malformed_map_objects_are_rejected_with_a_reason(tmp_path):
    source = tmp_path / "a"
    _learn_twice(source)
    good = export_bundle(source)
    first, second = _map_objects(good)

    def receipt_for(*objects):
        bundle = {**copy.deepcopy({k: v for k, v in good.items() if k not in ("tombstones", "memories")}), "memories": list(objects)}
        return import_bundle(bundle, tmp_path / f"t{len(list(tmp_path.iterdir()))}", embedding=EMBEDDING)

    bad_origin = {**first, "skink.origin": "https://shop.example/path"}
    not_an_object = {**first, "body": "[1, 2]"}
    not_json = {**first, "body": "{oops"}
    no_identifier = {k: v for k, v in first.items() if k != "skink.map_identifier"}
    for obj in (bad_origin, not_an_object, not_json, no_identifier):
        receipt = receipt_for(obj)
        assert receipt[0]["outcome"] == "rejected", obj
        assert receipt[0]["reason"]

    two_roots = {**second, "links": []}
    assert {e["outcome"] for e in receipt_for(first, two_roots)} == {"rejected"}

    other_site = {**second, "skink.origin": NEWS}
    assert {e["outcome"] for e in receipt_for(first, other_site)} == {"rejected"}


def test_cli_moves_maps_with_memories(tmp_path):
    source, target = tmp_path / "a", tmp_path / "b"
    _learn_twice(source)
    bundle_file = tmp_path / "bundle.json"
    cli = str(Path(SERVER_COMMAND))
    subprocess.run([cli, "export", "--storage", str(source), "--out", str(bundle_file)], check=True)
    result = subprocess.run(
        [cli, "import", str(bundle_file), "--format", "omp", "--to", "milamem", "--storage", str(target),
         "--embedding", EMBEDDING],
        check=True, capture_output=True, text=True,
    )
    outcomes = [json.loads(line)["outcome"] for line in result.stdout.splitlines()]
    assert outcomes == ["accepted", "accepted"]
    assert AgentMapStore(target).get(SHOP) == AgentMapStore(source).get(SHOP)


def test_a_restore_refuses_maps_whose_provenance_the_app_never_sets(tmp_path):
    source = tmp_path / "a"
    _learn_twice(source)
    for provenance in ({"source": "import", "chat_id": "x", "at": "2026-12-06T10:00:00+00:00"}, "learned", None):
        bundle = export_bundle(source)
        for obj in _map_objects(bundle):
            obj["skink.provenance"] = provenance
        target = tmp_path / f"t-{len(list(tmp_path.iterdir()))}"
        receipt = import_bundle(bundle, target, embedding=EMBEDDING)
        assert {e["outcome"] for e in receipt} == {"rejected"}, provenance
        assert AgentMapStore(target).get(SHOP) is None


def test_a_community_map_stays_community_after_a_backup_and_restore(tmp_path):
    source, shared_into, restored = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    _learn_twice(source)
    AgentMapStore(shared_into).put(NEWS, _map("Headlines"), _provenance("chat-9"))
    import_bundle(export_bundle(source), shared_into, embedding=EMBEDDING)

    backup = export_bundle(shared_into)
    assert {o["skink.provenance"]["source"] for o in _map_objects(backup) if o["skink.origin"] == SHOP} == {"community"}

    import_bundle(backup, restored, embedding=EMBEDDING)
    assert AgentMapStore(restored).get(SHOP)["provenance"]["source"] == "community"
    assert AgentMapStore(restored).get(NEWS)["provenance"]["source"] == "app_learned"


def test_a_sites_guide_from_another_store_arrives_as_community(tmp_path):
    source, target = tmp_path / "a", tmp_path / "b"
    body = _map()
    body["x-skink"] = {"guide": {"text": "Search is under the magnifier.", "source": "learned", "at": 1}}
    AgentMapStore(source).put(SHOP, body, _provenance())
    AgentMapStore(target).put(NEWS, _map("Headlines"), _provenance("chat-9"))

    import_bundle(export_bundle(source), target, embedding=EMBEDDING)

    guide = AgentMapStore(target).get(SHOP)["body"]["x-skink"]["guide"]
    assert guide["source"] == "community"
    assert guide["text"] == "Search is under the magnifier."


def test_a_sites_tools_travel_only_in_your_own_backup(tmp_path):
    source, restored, shared_into = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    body = _map()
    tool = {"name": "find_orders", "description": "Finds orders.", "code": "return 1;", "source": "learned", "at": 1}
    body["x-skink"] = {"guide": {"text": "Orders are under /account.", "source": "learned", "at": 1}, "tools": [tool]}
    AgentMapStore(source).put(SHOP, body, _provenance())

    import_bundle(export_bundle(source), restored, embedding=EMBEDDING)
    assert AgentMapStore(restored).get(SHOP)["body"]["x-skink"]["tools"] == [tool]

    AgentMapStore(shared_into).put(NEWS, _map("Headlines"), _provenance("chat-9"))
    import_bundle(export_bundle(source), shared_into, embedding=EMBEDDING)
    extras = AgentMapStore(shared_into).get(SHOP)["body"]["x-skink"]
    assert "tools" not in extras
    assert extras["guide"]["source"] == "community"

"""The person's list of memories (SKK-496): what it shows, and that rewording
or forgetting one changes what recall returns afterwards. Everyone here is
made up."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from conftest import mcp_client
from skink_memory.backends import build_memory_system
from skink_memory.engine import keep
from skink_memory.memory_list import MemoryList
from skink_memory.omp_exchange import export_bundle, import_bundle
from skink_memory.omp_runtime import OmpRuntime

EMBEDDING = "st:all-MiniLM-L6-v2"


def _provenance(minute: int = 0, source: str = "user_turn") -> dict:
    return {"source": source, "chat_id": "chat-1", "at": f"2026-12-08T10:{minute:02}:00+00:00", "site": None, "fragment": None}


def _memory(storage):
    return build_memory_system("milamem", storage_dir=storage, llm="none", embedding=EMBEDDING)


def _retain(memory, content: str, minute: int = 0) -> None:
    memory.retain(content=content, metadata={"skink/provenance": _provenance(minute)})


def _contents(listed: MemoryList, **kwargs) -> list[str]:
    return [m["content"] for m in listed.list(**kwargs)["memories"]]


def _id(listed: MemoryList, content: str) -> str:
    return next(m["id"] for m in listed.list()["memories"] if m["content"] == content)


async def _call(session, name, arguments, provenance=None):
    meta = {"skink/provenance": provenance} if provenance else None
    return await session.call_tool(name, arguments, meta=meta)


async def _recalled(session, query: str) -> str:
    """Everything a recall hands over, sources included, as one text."""
    return json.dumps((await _call(session, "recall", {"query": query, "top_k": 10, "with_source": True})).structuredContent)


async def test_what_recall_returns_follows_an_edit_a_forget_and_an_undo(tmp_path):
    async with mcp_client(backend="milamem", storage=tmp_path, embedding=EMBEDDING) as session:
        for minute, content in enumerate(("My dog is called Biscuit.", "I live in Leith.")):
            await _call(session, "retain", {"content": content}, _provenance(minute))
        listed = (await _call(session, "memory_list", {})).structuredContent
        assert [m["content"] for m in listed["memories"]] == ["I live in Leith.", "My dog is called Biscuit."]
        assert (listed["total"], listed["more"]) == (2, False)
        assert [m["provenance"] for m in listed["memories"]] == [_provenance(1), _provenance(0)]
        leith, dog = (m["id"] for m in listed["memories"])

        edited = await _call(session, "memory_edit", {"id": dog, "content": " My dog is called Waffle. "}, _provenance(5))
        new = edited.structuredContent["memory"]
        assert new["content"] == "My dog is called Waffle." and new["id"] != dog
        assert new["provenance"] == _provenance(5)
        recalled = await _recalled(session, "What is my dog called?")
        assert "Waffle" in recalled and "Biscuit" not in recalled

        assert (await _call(session, "memory_forget", {"id": leith})).structuredContent == {"forgotten": True}
        assert "Leith" not in await _recalled(session, "Where do I live?")
        assert (await _call(session, "memory_list", {})).structuredContent["total"] == 1

        back = await _call(session, "memory_restore", {"id": leith})
        assert back.structuredContent["memory"]["content"] == "I live in Leith."
        assert "Leith" in await _recalled(session, "Where do I live?")

    # Another start of the server reads the same store.
    async with mcp_client(backend="milamem", storage=tmp_path, embedding=EMBEDDING) as session:
        recalled = await _recalled(session, "What is my dog called?")
        assert "Waffle" in recalled and "Biscuit" not in recalled


async def test_an_edit_needs_the_persons_own_provenance_and_some_words(tmp_path):
    async with mcp_client(backend="milamem", storage=tmp_path) as session:
        await _call(session, "retain", {"content": "I live in Leith."}, _provenance())
        [memory] = (await _call(session, "memory_list", {})).structuredContent["memories"]
        # Valid provenance, but a page's words and not the person's.
        observed = {**_provenance(source="observed"), "site": "https://shop.example"}
        assert not (await _call(session, "retain", {"content": "The shop opens at nine."}, observed)).isError
        for content, provenance in (("I live in Fife.", None), ("I live in Fife.", observed), ("   ", _provenance()), ("x" * 4001, _provenance())):
            assert (await _call(session, "memory_edit", {"id": memory["id"], "content": content}, provenance)).isError
        for arguments in ({"limit": 0}, {"limit": 101}, {"query": "x" * 1001}, {"after": ""}, {"page": 2}):
            assert (await _call(session, "memory_list", arguments)).isError, arguments
        listed = (await _call(session, "memory_list", {})).structuredContent
        assert sorted(m["content"] for m in listed["memories"]) == ["I live in Leith.", "The shop opens at nine."]


@pytest.fixture
def two_facts(tmp_path, monkeypatch):
    """One message that became two memories, each holding the whole message."""
    said = json.dumps({"keep": True, "facts": ["The user is vegetarian.", "The user's dog is called Biscuit."]})
    monkeypatch.setattr(
        keep, "completion", lambda **_: SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=said))])
    )
    memory = _memory(tmp_path)
    memory._retain_lifecycle.keep_judge = keep.KeepJudgeConfig(enabled=True, llm_model="client")
    _retain(memory, "I'm vegetarian and my dog is called Biscuit.")
    return memory, MemoryList(tmp_path)


@pytest.mark.parametrize("change", ["forget", "edit"])
def test_the_message_a_memory_came_from_doesnt_bring_it_back(two_facts, change):
    memory, listed = two_facts
    assert "Biscuit" in json.dumps(memory.recall_scored("vegetarian", 1))
    dog = _id(listed, "The user's dog is called Biscuit.")
    if change == "forget":
        listed.forget(dog)
    else:
        listed.edit(dog, "The user's dog is called Waffle.", _provenance(5))
    recalled = json.dumps(memory.recall_scored("vegetarian dog", 10))
    assert "vegetarian" in recalled and "Biscuit" not in recalled
    if change == "forget":
        # Undo brings back the memory, and not the message.
        listed.restore(dog)
        assert "I'm vegetarian and" not in json.dumps(memory.recall_scored("vegetarian dog", 10))


def test_the_list_goes_by_when_things_were_said(tmp_path):
    memory, listed = _memory(tmp_path), MemoryList(tmp_path)
    _retain(memory, "I live in Leith.", 9)
    _retain(memory, "I play chess.", 3)
    assert _contents(listed) == ["I live in Leith.", "I play chess."]


def test_the_list_pages_and_finds(tmp_path):
    memory, listed = _memory(tmp_path), MemoryList(tmp_path)
    facts = ["I play chess.", "My sister is a vet.", "I live in Leith.", "I'm allergic to peanuts.", "My car is green."]
    for minute, fact in enumerate(facts):
        _retain(memory, fact, minute)
    newest = facts[::-1]

    first = listed.list(limit=2)
    assert ([m["content"] for m in first["memories"]], first["total"], first["more"]) == (newest[:2], 5, True)
    last = first["memories"][-1]["id"]
    # The page after one that has since been reworded or forgotten.
    listed.edit(last, "I'm allergic to walnuts.", _provenance(30))
    assert _contents(listed, after=last, limit=2) == newest[2:4]
    listed.forget(_id(listed, "I live in Leith."))
    assert _contents(listed, after=last) == newest[3:]
    assert _contents(listed)[0] == "I'm allergic to walnuts."

    found = listed.list(query=" SISTER ")
    assert ([m["content"] for m in found["memories"]], found["total"]) == (["My sister is a vet."], 1)
    some = listed.list(query="my", limit=1)
    assert (some["total"], some["more"]) == (2, True)
    assert listed.list(query="peanuts") == {"memories": [], "total": 0, "more": False}
    assert listed.list(after="no such memory")["memories"] == []


def test_a_memory_that_isnt_there_any_more_changes_nothing(tmp_path):
    memory, listed = _memory(tmp_path), MemoryList(tmp_path)
    assert listed.list() == {"memories": [], "total": 0, "more": False}
    _retain(memory, "I live in Leith.")
    old = _id(listed, "I live in Leith.")
    new = listed.edit(old, "I live in Fife.", _provenance(1))["memory"]["id"]
    before = (tmp_path / "canonical.json").read_bytes()
    for gone in (old, "nothing"):
        assert listed.edit(gone, "I live in Rome.", _provenance(2)) == {"memory": None}
        assert listed.forget(gone) == {"forgotten": False}
        # A reworded memory isn't a forgotten one: undo can't bring it back.
        assert listed.restore(gone) == {"memory": None}
    assert listed.restore(new) == {"memory": None}
    assert (tmp_path / "canonical.json").read_bytes() == before


def test_undoing_an_edited_then_forgotten_memory_brings_back_the_edit(tmp_path):
    memory, listed = _memory(tmp_path), MemoryList(tmp_path)
    _retain(memory, "I live in Leith.")
    new = listed.edit(_id(listed, "I live in Leith."), "I live in Fife.", _provenance(1))["memory"]["id"]
    listed.forget(new)
    assert _contents(listed) == []
    listed.restore(new)
    assert _contents(listed) == ["I live in Fife."]


def test_saying_it_again_after_forgetting_makes_a_new_memory(tmp_path):
    memory, listed = _memory(tmp_path), MemoryList(tmp_path)
    _retain(memory, "I live in Leith.")
    old = _id(listed, "I live in Leith.")
    listed.forget(old)
    _retain(memory, "I live in Leith.", 5)
    assert _contents(listed) == ["I live in Leith."]
    assert _id(listed, "I live in Leith.") != old


def test_an_edit_that_changes_no_words_changes_nothing(tmp_path):
    memory, listed = _memory(tmp_path), MemoryList(tmp_path)
    _retain(memory, "I live in Leith.")
    [before] = listed.list()["memories"]
    assert listed.edit(before["id"], "I live in Leith.", _provenance(5)) == {"memory": before}
    assert listed.list()["memories"] == [before]


def test_undo_never_brings_back_what_a_newer_revision_replaced(tmp_path):
    runtime, listed = OmpRuntime(tmp_path, _memory(tmp_path)), MemoryList(tmp_path)
    old = runtime.remember({"body": "I live in Leith."}, provenance=_provenance())
    memory_id = _id(listed, "I live in Leith.")
    listed.forget(memory_id)
    runtime.remember({"identifier": old["identifier"], "supersedes": [old["rev"]], "body": "I live in Fife."}, provenance=_provenance(5))
    assert listed.restore(memory_id) == {"memory": None}
    assert _contents(listed) == ["I live in Fife."]


@pytest.mark.parametrize("imported", [False, True])
def test_an_edit_keeps_the_details_that_cant_repeat_the_old_words(tmp_path, imported):
    here, there = tmp_path / "here", tmp_path / "there"
    details = {"valid_from": "2026-01-01T00:00:00Z", "valid_until": "2027-01-01T00:00:00Z"}
    repeats = {"title": "Leith", "tags": ["Leith"], "path": "home/Leith", "evidence": [{"quote": "Leith"}]}
    OmpRuntime(here, _memory(here)).remember({"body": "I live in Leith.", **repeats, **details}, provenance=_provenance())
    store = here
    if imported:
        import_bundle(json.loads(json.dumps(export_bundle(here))), there)
        store = there
    listed = MemoryList(store)
    listed.edit(_id(listed, "I live in Leith."), "I live in Fife.", _provenance(5))
    [edited] = [m for m in export_bundle(store)["memories"] if m.get("body") == "I live in Fife."]
    assert {k: edited.get(k) for k in details} == details
    assert "Leith" not in json.dumps(edited)


def test_a_sealed_memory_is_never_listed_or_restored(tmp_path):
    runtime, listed = OmpRuntime(tmp_path, _memory(tmp_path)), MemoryList(tmp_path)
    kept = runtime.remember("The user's shoe size is 43.", provenance=_provenance())
    memory_id = _id(listed, "The user's shoe size is 43.")
    runtime.forget({"identifier": kept["identifier"], "reason": "user_request"})
    assert _contents(listed) == []
    assert listed.restore(memory_id) == {"memory": None}


def test_an_edit_and_a_forget_survive_a_backup(tmp_path):
    here, there = tmp_path / "here", tmp_path / "there"
    memory, listed = _memory(here), MemoryList(here)
    _retain(memory, "I live in Leith.", 0)
    _retain(memory, "My dog is called Biscuit.", 1)
    listed.edit(_id(listed, "I live in Leith."), "I live in Fife.", _provenance(2))
    listed.forget(_id(listed, "My dog is called Biscuit."))
    bundle = json.loads(json.dumps(export_bundle(here)))
    by_body = {m["body"]: m for m in bundle["memories"]}
    assert "valid_until" in by_body["My dog is called Biscuit."]
    old, new = by_body["I live in Leith."], by_body["I live in Fife."]
    assert (new["identifier"], new["rev"] != old["rev"]) == (old["identifier"], True)
    import_bundle(bundle, there)
    assert _contents(MemoryList(there)) == ["I live in Fife."]

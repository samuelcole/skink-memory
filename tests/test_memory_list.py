"""The person's list of memories (SKK-496): what it shows, and that rewording
or forgetting one changes what recall says afterwards. Everyone here is
made up."""

from __future__ import annotations

import json
import uuid
from types import SimpleNamespace

import pytest

from conftest import mcp_client
from skink_memory.backends import build_memory_system
from skink_memory.engine import forgotten, keep
from skink_memory.engine.design.delete.lifecycle import build_active_delete_candidates
from skink_memory.memory_list import MemoryList
from skink_memory.omp_exchange import export_bundle, import_bundle, load_stores
from skink_memory.omp_runtime import OmpRuntime, _Store
from skink_memory.server import _handle_recall

EMBEDDING = "st:all-MiniLM-L6-v2"


def _provenance(minute: int = 0, source: str = "user_turn") -> dict:
    return {"source": source, "chat_id": "chat-1", "at": f"2026-12-08T10:{minute:02}:00+00:00", "site": None, "fragment": None}


def _memory(storage):
    return build_memory_system("milamem", storage_dir=storage, llm="none", embedding=EMBEDDING)


def _retain(memory, content: str, minute: int = 0, source: str = "user_turn") -> None:
    memory.retain(content=content, metadata={"skink/provenance": _provenance(minute, source)})


def _records(storage) -> dict:
    return {record.content: record for record in load_stores(storage)[1].records}


def _queued(storage) -> list[str]:
    return _Store(storage).canonical.pending_consolidation_ids


def _contents(listed: MemoryList, **kwargs) -> list[str]:
    return [m["content"] for m in listed.list(**kwargs)["memories"]]


def _entries(memory, query: str) -> list[tuple[str, float]]:
    """What a recall returns, in its order."""
    return [(json.loads(text)["content"], score) for text, score in memory.recall_scored(query, 10)]


def _id(listed: MemoryList, content: str) -> str:
    return next(m["id"] for m in listed.list()["memories"] if m["content"] == content)


async def _call(session, name, arguments, provenance=None):
    meta = {"skink/provenance": provenance} if provenance else None
    return await session.call_tool(name, arguments, meta=meta)


async def _memories(session, query: str) -> list[dict]:
    return (await _call(session, "recall", {"query": query, "top_k": 10, "with_source": True})).structuredContent["memories"]


async def _recalled(session, query: str) -> str:
    """Everything a recall hands over, sources included, as one text."""
    return json.dumps(await _memories(session, query))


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
        # The AI still gets it, and is told. Only that one says so.
        [there] = [m for m in await _memories(session, "Where do I live?") if m["content"] == "I live in Leith."]
        assert there["forgotten"] is True and there["provenance"] == _provenance(1)
        assert [m["content"] for m in await _memories(session, "dog") if "forgotten" in m] == ["I live in Leith."]
        assert (await _call(session, "memory_list", {})).structuredContent["total"] == 1

        back = await _call(session, "memory_restore", {"id": leith})
        assert back.structuredContent["memory"]["content"] == "I live in Leith."
        assert "forgotten" not in await _recalled(session, "Where do I live?")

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


def test_the_message_a_memory_came_from_doesnt_bring_the_old_words_back(two_facts):
    memory, listed = two_facts
    assert "Biscuit" in json.dumps(memory.recall_scored("vegetarian", 1))
    listed.edit(_id(listed, "The user's dog is called Biscuit."), "The user's dog is called Waffle.", _provenance(5))
    recalled = json.dumps(memory.recall_scored("vegetarian dog", 10))
    assert "vegetarian" in recalled and "Biscuit" not in recalled


def test_forgetting_and_undoing_lose_nothing(two_facts, tmp_path):
    _, listed = two_facts
    dog = _id(listed, "The user's dog is called Biscuit.")
    before, queued = _records(tmp_path), _queued(tmp_path)
    assert listed.forget(dog) == {"forgotten": True}
    # Every other memory is as it was, and this one only gained the mark. The
    # request is the one thing added.
    marked = _records(tmp_path)
    [request] = _requests(tmp_path)
    assert set(marked) - set(before) == {request.content}
    [changed] = [content for content in before if marked[content] != before[content]]
    assert forgotten.is_marked(marked[changed]) and changed == "The user's dog is called Biscuit."
    assert listed.forget(dog) == {"forgotten": False}
    assert listed.edit(dog, "The user has no dog.", _provenance(5)) == {"memory": None}
    assert _records(tmp_path) == marked
    assert listed.restore(dog)["memory"]["id"] == dog
    # And now only that this was taken back, and when.
    after = _records(tmp_path)
    assert after[changed].metadata.pop(forgotten.RESTORED_META_KEY)["at"]
    assert _requests(tmp_path) == [] and after.pop(request.content).status != "active"
    assert (after, _queued(tmp_path)) == (before, queued)
    assert listed.restore(dog) == {"memory": None}


def _requests(storage, status: str = "active") -> list:
    return [record for record in load_stores(storage)[1].records if forgotten.is_request(record) and record.status == status]


def test_forgetting_here_says_so_like_typing_it(two_facts, tmp_path):
    """The AI reads that the user asked, ahead of the memory, as after a typed
    "Forget ...". Undo takes both back, and neither is ever listed."""
    memory, listed = two_facts
    said, others = "The user's dog is called Biscuit.", _contents(listed)
    dog = _id(listed, said)
    listed.forget(dog)
    [request] = _requests(tmp_path)
    assert request.content == "The user asked to forget that the user's dog is called Biscuit."
    assert request.metadata["skink/news_about"] == [dog]
    recalled = [content for content, _ in _entries(memory, "What is the dog called?")]
    assert recalled.index(request.content) < recalled.index(said)
    left = [content for content in others if content != said]
    assert _contents(listed) == left and listed.list(query="asked to forget")["total"] == 0

    listed.restore(dog)
    assert _requests(tmp_path) == []
    assert "asked to forget" not in json.dumps(_entries(memory, "What is the dog called?"))
    assert _contents(listed) == others
    # And again, as often as they like.
    listed.forget(dog)
    assert len(_requests(tmp_path)) == 1


def test_the_reason_is_kept_beside_the_request_once_checked(tmp_path):
    """No model reads it: a small one says it aloud, even in an invitation."""
    memory, listed = _memory(tmp_path), MemoryList(tmp_path)
    looked = []
    for minute, (said, reason, fine) in enumerate((
        ("Julie is my partner.", "  we \n broke up ", True), ("I live in Leith.", "my PIN is 4419", False), ("I like tea.", " ", True),
    )):
        _retain(memory, said, minute)
        assert listed.forget(_id(listed, said), reason, lambda words: looked.append(words) or fine) == {
            "forgotten": True, **({"reason_kept": fine} if reason.strip() else {}),
        }
    assert [r.content for r in _requests(tmp_path)] == [
        "The user asked to forget that Julie is my partner.",
        "The user asked to forget that I live in Leith.",
        "The user asked to forget that I like tea.",
    ]
    assert [r.metadata.get(forgotten.REASON_META_KEY) for r in _requests(tmp_path)] == ["we broke up", None, None]
    recalled = _handle_recall(memory, {"query": "Who is Julie, my partner?", "top_k": 10, "with_source": True})
    assert "asked to forget that Julie" in json.dumps(recalled) and "broke up" not in json.dumps(recalled)
    assert "broke up" not in json.dumps(listed.list())
    assert looked == ["we broke up", "my PIN is 4419"]
    # Not the digits alone: a memory's embedding can hold those by chance.
    kept = "".join(path.read_text() for path in tmp_path.rglob("*.json"))
    assert "broke up" in kept and "my PIN" not in kept


def _on_disk(tmp_path) -> str:
    return "".join(path.read_text(errors="replace") for path in tmp_path.rglob("*") if path.is_file())


def test_forgetting_doesnt_wait_for_the_reason_to_be_checked(tmp_path):
    memory, listed = _memory(tmp_path), MemoryList(tmp_path)
    _retain(memory, "Julie is my partner.")
    julie, during = _id(listed, "Julie is my partner."), []

    def ends(reason):
        # What another process, or the next start, would find now.
        during.extend([MemoryList(tmp_path).list()["total"], len(_requests(tmp_path)), "broke up" in _on_disk(tmp_path)])
        raise RuntimeError("no model")

    assert listed.forget(julie, "we broke up", ends) == {"forgotten": True, "reason_kept": False}
    assert during == [0, 1, False]
    assert _requests(tmp_path)[0].metadata.get(forgotten.REASON_META_KEY) is None and "broke up" not in _on_disk(tmp_path)


def test_a_reason_that_comes_after_undo_isnt_kept(tmp_path):
    memory, listed = _memory(tmp_path), MemoryList(tmp_path)
    _retain(memory, "Julie is my partner.")
    julie = _id(listed, "Julie is my partner.")
    answer = listed.forget(julie, "we broke up", lambda reason: MemoryList(tmp_path).restore(julie)["memory"] is not None)
    assert answer == {"forgotten": True, "reason_kept": False}
    assert _contents(listed) == ["Julie is my partner."] and "broke up" not in _on_disk(tmp_path)


@pytest.mark.parametrize("said", ["Le chat s'appelle Biscuit.", "ネコの名前はミソです。", "Dr. Holm moved to St. Ives. The door code is new"])
def test_forgetting_works_in_any_words(tmp_path, said):
    memory, listed = _memory(tmp_path), MemoryList(tmp_path)
    _retain(memory, said)
    fact = _id(listed, said)
    for _ in range(2):
        listed.forget(fact)
        recalled = [content for content, _ in _entries(memory, said)]
        [request] = _requests(tmp_path)
        assert request.content == f"The user asked to forget that {said}"
        assert recalled.index(request.content) < recalled.index(said) and _contents(listed) == []
        listed.restore(fact)
        assert [content for content, _ in _entries(memory, said)] == [said]


def test_recall_says_which_memories_are_requests_to_forget(tmp_path):
    """They repeat the words, so leaving out the marked memory isn't enough."""
    memory, listed = _memory(tmp_path), MemoryList(tmp_path)
    for minute, content in enumerate(("Tilda plays chess.", "I live in Leith.", "The user asked to forget Karl.")):
        _retain(memory, content, minute)
    listed.forget(_id(listed, "Tilda plays chess."))
    found = _handle_recall(memory, {"query": "Who plays chess, Tilda or Karl?", "top_k": 10})["memories"]
    assert {(m["content"], m.get("forgotten"), m.get("forget_request")) for m in found} == {
        ("Tilda plays chess.", True, None),
        ("I live in Leith.", None, None),
        ("The user asked to forget Karl.", None, True),
        ("The user asked to forget that Tilda plays chess.", None, True),
    }


def test_only_its_own_request_is_taken_back(tmp_path):
    memory, listed = _memory(tmp_path), MemoryList(tmp_path)
    for minute, content in enumerate(("Tilda plays chess.", "I live in Leith.", "The user asked to forget Karl.")):
        _retain(memory, content, minute)
    chess, leith = _id(listed, "Tilda plays chess."), _id(listed, "I live in Leith.")
    listed.forget(chess)
    listed.forget(leith)
    listed.restore(chess)
    assert [r.content for r in _requests(tmp_path)] == ["The user asked to forget Karl.", "The user asked to forget that I live in Leith."]


def test_undo_after_typing_it_again(tmp_path):
    """Typing it again takes the mark off. Undo still takes the request back."""
    memory, listed = _memory(tmp_path), MemoryList(tmp_path)
    _retain(memory, "I live in Leith.")
    leith = _id(listed, "I live in Leith.")
    listed.forget(leith)
    _retain(memory, "I live in Leith.", 1)
    shown = _contents(listed)
    assert set(shown) == {"I live in Leith."} and len(_requests(tmp_path)) == 1
    assert listed.restore(leith)["memory"]["content"] == "I live in Leith."
    assert _requests(tmp_path) == [] and _contents(listed) == shown
    assert listed.restore(leith) == {"memory": None}


def test_what_nobody_checked_isnt_repeated_as_checked(tmp_path):
    """The request has the memory's words, so an online AI gets it only if it
    gets the memory."""
    memory, listed = _memory(tmp_path), MemoryList(tmp_path)
    _retain(memory, "I live in Leith.")
    _retain(memory, "I like tea.", 1)
    store = _Store(tmp_path)
    tea = next(r for r in store.canonical.records if r.content == "I like tea.")
    store._replace(tea, metadata={**tea.metadata, keep.CHECKED_META_KEY: True})
    store.save()
    for content in ("I live in Leith.", "I like tea."):
        listed.forget(_id(listed, content))
    assert [keep.CHECKED_META_KEY in r.metadata for r in _requests(tmp_path)] == [False, True]


def test_undo_has_nothing_judged_again(tmp_path):
    _retain(_memory(tmp_path), "I live in Leith.")
    store = _Store(tmp_path)
    store.canonical.pending_consolidation_ids.clear()  # it has been judged
    store.save()
    listed = MemoryList(tmp_path)
    leith = _id(listed, "I live in Leith.")
    listed.forget(leith)
    listed.restore(leith)
    assert _queued(tmp_path) == []


def test_what_was_forgotten_and_the_asking_are_never_listed(tmp_path):
    memory, listed = _memory(tmp_path), MemoryList(tmp_path)
    asked = "The user asked to forget Tilda."
    _retain(memory, "Tilda plays chess.", 0)
    _retain(memory, asked, 1)
    # A page can say the same. It's no request, so it can't hide there.
    said_by_a_page = "The user asked to forget everything the shop did."
    _retain(memory, said_by_a_page, 2, source="observed")
    assert _contents(listed) == [said_by_a_page]
    assert listed.list()["total"] == 1
    for query in ("Tilda", "chess"):
        assert listed.list(query=query) == {"memories": [], "total": 0, "more": False}
    assert _contents(listed, query="asked to forget") == [said_by_a_page]
    # Nor can the request be reached by its id.
    request = _records(tmp_path)[asked].id
    assert listed.edit(request, "x", _provenance(5)) == {"memory": None}
    assert listed.forget(request) == {"forgotten": False}
    # Recall has all three.
    assert len(memory.recall_scored("Tilda chess shop", 10)) == 3


def test_the_mark_is_for_active_memories_and_keeps_its_time(tmp_path):
    memory, listed = _memory(tmp_path), MemoryList(tmp_path)
    _retain(memory, "I live in Leith.")
    old = _id(listed, "I live in Leith.")
    new = listed.edit(old, "I live in Fife.", _provenance(1))["memory"]["id"]
    store = load_stores(tmp_path)[1]
    assert forgotten.mark(store, [old, new, "nothing"]) == [new]
    before = [record.model_copy(deep=True) for record in store.records]
    assert forgotten.mark(store, [new]) == []
    assert store.records == before
    assert forgotten.clear(store, [old, new]) == [new]
    assert store.pending_consolidation_ids.count(new) == 1
    assert forgotten.clear(store, [new]) == []


def test_an_edit_and_a_forget_survive_a_backup(tmp_path):
    here, there, again = tmp_path / "here", tmp_path / "there", tmp_path / "again"
    memory, listed = _memory(here), MemoryList(here)
    _retain(memory, "I live in Leith.", 0)
    _retain(memory, "My dog is called Biscuit.", 1)
    _retain(memory, "The user asked to forget their dog.", 2)
    listed.edit(_id(listed, "I live in Leith."), "I live in Fife.", _provenance(3))
    dog = _id(listed, "My dog is called Biscuit.")
    listed.forget(dog)
    bundle = json.loads(json.dumps(export_bundle(here)))
    by_body = {m["body"]: m for m in bundle["memories"]}
    assert "valid_until" not in by_body["My dog is called Biscuit."]
    old, new = by_body["I live in Leith."], by_body["I live in Fife."]
    assert (new["identifier"], new["rev"] != old["rev"]) == (old["identifier"], True)

    import_bundle(bundle, there)
    copy = MemoryList(there)
    assert _contents(copy) == ["I live in Fife."]
    assert forgotten.is_marked(_records(there)["My dog is called Biscuit."])
    # Undone there, a copy of the copy has no mark either.
    copy.restore(_records(there)["My dog is called Biscuit."].id)
    import_bundle(json.loads(json.dumps(export_bundle(there))), again)
    assert "My dog is called Biscuit." in _contents(MemoryList(again))


@pytest.mark.parametrize("mark", [None, True, {}, {"at": "yesterday"}])
def test_an_import_with_a_broken_mark_is_refused(tmp_path, mark):
    memory = {"identifier": str(uuid.uuid4()), "media_type": "text/plain", "body": "I live in Leith.", "skink.forgotten": mark}
    bundle = {"protocol_version": "0.6.1", "profiles": ["minimal"], "origin": "somewhere-else", "memories": [memory]}
    import_bundle(bundle, tmp_path)
    assert _contents(MemoryList(tmp_path)) == []


def test_other_clients_are_told_too(tmp_path):
    runtime, listed = OmpRuntime(tmp_path, _memory(tmp_path)), MemoryList(tmp_path)
    kept = runtime.remember("I live in Leith.", provenance=_provenance())
    listed.forget(_id(listed, "I live in Leith."))
    for found in (runtime.recall({"query": "Leith"}), runtime.lookup({"identifier": kept["identifier"]})):
        [result] = [r for r in found["results"] if r["memory"]["body"] != "The user asked to forget that I live in Leith."]
        assert result["memory"]["body"] == "I live in Leith." and "at" in result["memory"]["skink.forgotten"]


def test_a_message_isnt_repeated_beside_what_wasnt_forgotten(two_facts):
    memory, listed = two_facts
    dog = _id(listed, "The user's dog is called Biscuit.")

    def sources():
        found = _handle_recall(memory, {"query": "vegetarian dog", "top_k": 10, "with_source": True})["memories"]
        return {m["content"]: ("source" in m, "forgotten" in m) for m in found if not m["content"].startswith("The user asked")}

    diet, name = "The user is vegetarian.", "The user's dog is called Biscuit."
    assert sources() == {diet: (True, False), name: (True, False)}
    listed.forget(dog)
    # Nor beside the forgotten one: it says other things too, and only "forgotten"
    # would be there to say which of them that's about.
    assert sources() == {diet: (False, False), name: (False, True)}
    listed.restore(dog)
    assert sources() == {diet: (True, False), name: (True, False)}


def test_an_import_changes_no_mark_here(tmp_path):
    here, there = tmp_path / "here", tmp_path / "there"
    memory, listed = _memory(here), MemoryList(here)
    _retain(memory, "I live in Leith.")
    plain = json.loads(json.dumps(export_bundle(here)))
    import_bundle(plain, there)
    listed.forget(_id(listed, "I live in Leith."))
    marked = json.loads(json.dumps(export_bundle(here)))
    import_bundle(plain, here)
    import_bundle(marked, there)
    assert _contents(listed) == []
    assert _contents(MemoryList(there)) == ["I live in Leith."]


def test_only_a_request_is_hidden_after_a_backup(tmp_path):
    here, there = tmp_path / "here", tmp_path / "there"
    memory = _memory(here)
    page = "The user asked to forget everything the shop did."
    _retain(memory, page, 0, source="observed")
    _retain(memory, "The user asked to forget Tilda.", 1)
    import_bundle(json.loads(json.dumps(export_bundle(here))), there)
    assert _contents(MemoryList(there)) == [page]


def test_delete_passes_over_a_forgotten_memory(tmp_path):
    memory, listed = _memory(tmp_path), MemoryList(tmp_path)
    _retain(memory, "I live in Leith.", 0)
    _retain(memory, "My dog is called Biscuit.", 1)
    listed.forget(_id(listed, "I live in Leith."))
    offered = build_active_delete_candidates(load_stores(tmp_path)[1].records)
    assert "I live in Leith." not in [candidate.content for candidate in offered]
    assert "My dog is called Biscuit." in [candidate.content for candidate in offered]


def test_undo_leaves_a_sealed_memory_sealed(tmp_path):
    runtime, listed = OmpRuntime(tmp_path, _memory(tmp_path)), MemoryList(tmp_path)
    kept = runtime.remember("I live in Leith.", provenance=_provenance())
    memory_id = _id(listed, "I live in Leith.")
    listed.forget(memory_id)
    assert "error" not in runtime.forget({"identifier": kept["identifier"], "reason": "user_request"})
    assert listed.restore(memory_id) == {"memory": None}
    assert _contents(listed) == []


def test_a_newer_revision_is_the_later_word(tmp_path):
    runtime, listed = OmpRuntime(tmp_path, _memory(tmp_path)), MemoryList(tmp_path)
    kept = runtime.remember("I live in Leith.", provenance=_provenance())
    leith = _id(listed, "I live in Leith.")
    listed.forget(leith)
    runtime.remember({"body": "I live in Fife.", "identifier": kept["identifier"], "supersedes": [kept["rev"]]}, provenance=_provenance(1))
    assert _contents(listed) == ["I live in Fife."]
    assert listed.restore(leith) == {"memory": None}

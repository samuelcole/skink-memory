"""The person's list of memories (SKK-496): what it shows, and that rewording
or forgetting one changes what recall says afterwards. Everyone here is
made up."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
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
        # Import while the memory is valid, independent of the test runner's date.
        import_bundle(json.loads(json.dumps(export_bundle(here))), there, now=datetime(2026, 12, 9, tzinfo=UTC))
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


def test_same_words_typed_in_chat_are_not_a_settings_receipt(tmp_path):
    memory = _memory(tmp_path)
    _retain(memory, forgotten.LIST_REQUEST)
    hits = _handle_recall(memory, {'query': 'memory', 'top_k': 10})['memories']
    assert [h['content'] for h in hits] == [forgotten.LIST_REQUEST]


def test_settings_requests_do_not_fill_the_recall_limit(tmp_path):
    memory, listed = _memory(tmp_path), MemoryList(tmp_path)
    facts = ['My family lives in Leith.', 'I play the cello.', 'I have a dog.', 'I like tea.']
    errands = [f'I need to pick up parcel number {i}.' for i in range(12)]
    for minute, text in enumerate(facts + errands):
        _retain(memory, text, minute)

    def hits(query):
        return _handle_recall(_memory(tmp_path), {'query': query, 'top_k': 10})['memories']

    questions = ['What do you remember about me?', 'What memories do you have of my family?']
    before = [[hit['content'] for hit in hits(query) if hit['content'] in facts] for query in questions]
    assert any(before)
    for text in errands:
        assert listed.forget(_id(listed, text))['forgotten']
    for query, expected in zip(questions, before, strict=True):
        found = hits(query)
        assert [hit['content'] for hit in found if not hit.get('forgotten')] == expected


def test_forget_only_the_selected_memory_after_restart(two_facts, tmp_path):
    _, listed = two_facts
    name, diet = "The user's dog is called Biscuit.", "The user is vegetarian."
    dog = _id(listed, name)
    assert listed.forget(dog) == {"forgotten": True}
    reopened = MemoryList(tmp_path)
    assert _contents(reopened) == [diet]
    assert reopened.list(query="Biscuit")["total"] == 0
    assert reopened.forget(dog) == {"forgotten": False}
    [request] = [r for r in _records(tmp_path).values() if forgotten.is_request(r)]
    assert request.metadata["skink/news_about"] == [dog]
    assert request.content == "The user asked to forget a memory in Settings."
    hits = _handle_recall(_memory(tmp_path), {"query": "dog", "top_k": 10})["memories"]
    assert [h["content"] for h in hits if h.get("forgotten")] == [name]
    assert request.metadata[forgotten.MATCHED_FORGET] is True
    assert all(h['content'] != request.content for h in hits)
    assert [h["content"] for h in hits if not h.get("forgotten") and not h.get("matched_forget")] == [diet]


@pytest.mark.parametrize('reason,accepted', [('  moved\n away ', True), ('my PIN is 4419', False), (' \t', None)])
def test_reason_checked_only_after_forgetting(two_facts, tmp_path, reason, accepted):
    _, listed = two_facts
    dog = _id(listed, "The user's dog is called Biscuit.")
    checked = []

    def check(words):
        checked.append((words, MemoryList(tmp_path).list()['total'], words in json.dumps(export_bundle(tmp_path))))
        return accepted

    answer = listed.forget(dog, reason, check)
    words = ' '.join(reason.split())
    assert answer == {'forgotten': True, **({'reason_kept': accepted} if words else {})}
    assert checked == ([(words, 1, False)] if words else [])
    [request] = [r for r in _records(tmp_path).values() if forgotten.is_request(r)]
    assert request.metadata.get('skink/forget_reason') == (words if accepted else None)
    assert request.metadata['skink/news_about'] == [dog]
    if words:
        assert (words in json.dumps(export_bundle(tmp_path))) == accepted
        assert words not in json.dumps(listed.list())
        assert words not in json.dumps(_handle_recall(_memory(tmp_path), {'query': 'dog', 'with_source': True}))
        assert words not in request.content
        if not accepted:
            assert all(words.encode() not in p.read_bytes() for p in tmp_path.rglob('*') if p.is_file())
    assert listed.forget(dog, 'second', check) == {'forgotten': False}
    assert len(checked) == bool(words)


@pytest.mark.parametrize('outcome', ['timeout', 'restore', 'unchecked_online'])
def test_reason_not_saved_when_check_cannot_finish(tmp_path, outcome):
    memory, listed = _memory(tmp_path), MemoryList(tmp_path)
    _retain(memory, 'I live in Leith.')
    address = _id(listed, 'I live in Leith.')
    checked = []

    def check(words):
        checked.append(words)
        if outcome == 'timeout':
            raise TimeoutError()
        listed.restore(address)
        return True

    token = keep.CHECKED_ONLY.set(outcome == 'unchecked_online')
    try:
        assert listed.forget(address, 'moved away', check) == {'forgotten': True, 'reason_kept': False}
    finally:
        keep.CHECKED_ONLY.reset(token)
    assert checked == ([] if outcome == 'unchecked_online' else ['moved away'])
    assert 'moved away' not in json.dumps(export_bundle(tmp_path))
    assert listed.list()['total'] == int(outcome == 'restore')


def test_reason_in_a_backup_is_not_served_after_import(tmp_path):
    source, copy = tmp_path / 'original', tmp_path / 'copy'
    _retain(_memory(source), 'I like tea.')
    listed, reason = MemoryList(source), 'changed tastes'
    assert listed.forget(_id(listed, 'I like tea.'), reason, lambda words: True)['reason_kept']
    bundle = json.dumps(export_bundle(source))
    assert reason in bundle
    import_bundle(json.loads(bundle), copy)
    assert reason not in json.dumps(MemoryList(copy).list())
    assert reason not in json.dumps(_handle_recall(_memory(copy), {'query': 'tea', 'with_source': True}))
    assert all('skink/forget_reason' not in row.metadata for row in _records(copy).values())
    # The original object survives inside the import envelope for re-export.
    assert reason in json.dumps(export_bundle(copy))


async def test_reason_on_the_wire_without_a_judge(tmp_path):
    _retain(_memory(tmp_path), 'I like tea.')
    tea = _id(MemoryList(tmp_path), 'I like tea.')
    async with mcp_client(backend='milamem', storage=tmp_path) as session:
        async def forget(reason):
            return await session.call_tool('memory_forget', {'id': tea, 'reason': reason, 'checked_only': True})
        assert (await forget('x' * 301)).isError
        assert (await forget('x' * 300)).structuredContent == {'forgotten': True, 'reason_kept': False}
    assert MemoryList(tmp_path).list()['total'] == 0


def test_forgetting_and_undoing_lose_nothing(two_facts, tmp_path):
    _, listed = two_facts
    dog = _id(listed, "The user's dog is called Biscuit.")
    before, queued = _records(tmp_path), _queued(tmp_path)
    assert listed.forget(dog) == {"forgotten": True}
    # Every other memory is as it was, and this one only gained the mark.
    marked = _records(tmp_path)
    [request] = set(marked) - set(before)
    assert forgotten.is_request(marked[request])
    [changed] = [content for content in before if marked[content] != before[content]]
    assert forgotten.is_marked(marked[changed]) and changed == "The user's dog is called Biscuit."
    assert listed.forget(dog) == {"forgotten": False}
    assert listed.edit(dog, "The user has no dog.", _provenance(5)) == {"memory": None}
    assert _records(tmp_path) == marked
    assert listed.restore(dog)["memory"]["id"] == dog
    # And now only that this was taken back, and when.
    after = _records(tmp_path)
    assert after[changed].metadata.pop(forgotten.RESTORED_META_KEY)["at"]
    assert after.pop(request).status == "deleted"
    assert (after, _queued(tmp_path)) == (before, queued)
    assert listed.restore(dog) == {"memory": None}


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
    hits = _handle_recall(_memory(there), {"query": "dog", "top_k": 10})["memories"]
    assert all(h['content'] != forgotten.LIST_REQUEST for h in hits)
    assert all("Biscuit" not in h["content"] for h in hits if not h.get("forgotten"))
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
        [result] = [r for r in found["results"] if r["memory"]["body"] != "The user asked to forget a memory in Settings."]
        assert result["memory"]["body"] == "I live in Leith." and "at" in result["memory"]["skink.forgotten"]


def test_a_message_isnt_repeated_beside_what_wasnt_forgotten(two_facts):
    memory, listed = two_facts
    dog = _id(listed, "The user's dog is called Biscuit.")

    def sources():
        found = _handle_recall(memory, {"query": "vegetarian dog", "top_k": 10, "with_source": True})["memories"]
        return {m["content"]: ("source" in m, "forgotten" in m) for m in found}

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
    assert [candidate.content for candidate in offered] == [
        "My dog is called Biscuit.", "The user asked to forget a memory in Settings.",
    ]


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

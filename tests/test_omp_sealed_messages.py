"""One message can become several memories, and an export carries the message
with each. Once one of them is sealed, its words mustn't leave with the others."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest
from omp_validate import validate_export
from skink_memory.backends import build_memory_system
from skink_memory.cli import run_export
from skink_memory.engine import keep, same_thing
from skink_memory.memory_list import MemoryList
from skink_memory.omp_exchange import export_bundle, import_bundle
from skink_memory.omp_runtime import OmpRuntime
from skink_memory.provenance import PROVENANCE_META_KEY
from skink_memory.server import _handle_recall

DOG, DIET, CHESS = "The user's dog is called Biscuit.", "The user is vegetarian.", "The user plays chess."
MESSAGE = "I'm vegetarian and my dog is called Biscuit."
FACTS = {MESSAGE: [DIET, DOG], "I play chess.": [CHESS]}
USER_TURN = {"source": "user_turn", "chat_id": "chat-1", "at": "2026-12-06T10:00:00+00:00", "site": None, "fragment": None}


def _memory(storage: Path):
    return build_memory_system("milamem", storage_dir=storage, llm="none", embedding="st:all-MiniLM-L6-v2")


def _seal(storage: Path, body: str) -> None:
    [obj] = [o for o in export_bundle(storage)["memories"] if o["body"] == body]
    request = {"identifier": obj["identifier"], "reason": "user_request"}
    if "origin" in obj:
        request["origin"] = obj["origin"]
    assert OmpRuntime(storage, _memory(storage)).forget(request) == {"receipt": {"outcome": "forgotten"}}


def _export(storage: Path) -> dict[str, dict]:
    bundle = export_bundle(storage)
    assert validate_export(bundle) == []
    return {obj["body"]: obj for obj in bundle["memories"]}


@pytest.fixture
def store(tmp_path, monkeypatch) -> Path:
    """Two memories from one message, and one from another."""
    def judged(**kwargs):
        asked = json.dumps(kwargs, default=str)
        facts = next(facts for said, facts in FACTS.items() if said in asked)
        reply = json.dumps({"keep": True, "facts": facts})
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))])

    monkeypatch.setattr(keep, "completion", judged)
    storage = tmp_path / "store"
    memory = _memory(storage)
    memory._retain_lifecycle.keep_judge = keep.KeepJudgeConfig(enabled=True, llm_model="client")
    for said in FACTS:
        memory.retain(content=said, metadata={PROVENANCE_META_KEY: USER_TURN})
    return storage


def test_an_export_leaves_out_the_message_a_sealed_memory_came_from(store):
    before = _export(store)
    assert set(before) == {DIET, DOG, CHESS}
    assert before[DIET]["skink.milamem"]["raw"]["content"] == MESSAGE

    _seal(store, DOG)

    after = _export(store)
    assert set(after) == {DIET, CHESS}
    assert "Biscuit" not in json.dumps(export_bundle(store))
    # The others keep their own words, identity and provenance, and say what's missing.
    for key in ("identifier", "rev", "created_at", "skink.provenance"):
        assert after[DIET][key] == before[DIET][key]
    assert after[DIET]["skink.milamem"]["raw"] is None
    assert after[DIET]["skink.milamem"]["source_left_out"] == "sealed"
    # A message with nothing sealed in it still travels whole.
    assert after[CHESS] == before[CHESS]
    assert "Biscuit" in (store / "raw.json").read_text(), "sealed, never erased"


@pytest.mark.parametrize("option", [None, "--out", "--bundle"], ids=["stdout", "file", "bundle"])
def test_cli_export_keeps_sealed_words_out(store, tmp_path, capsys, option):
    _seal(store, DOG)
    target = tmp_path / "export"
    args = ["--storage", str(store)]
    if option:
        args.extend([option, str(target)])
    run_export(args)
    text = capsys.readouterr().out
    if option:
        files = list(target.iterdir()) if option == "--bundle" else [target]
        if os.name == "posix":
            for path in files:
                assert stat.S_IMODE(path.stat().st_mode) == 0o600
        text += "".join(path.read_text() for path in files)
    assert DIET in text
    assert "Biscuit" not in text


def test_an_export_without_the_message_imports_and_exports_again(store, tmp_path):
    _seal(store, DOG)
    first = export_bundle(store)
    receipt = import_bundle(first, tmp_path / "copy")
    assert [entry["outcome"] for entry in receipt] == ["accepted"] * 3  # the tombstone and two memories
    second = _export(tmp_path / "copy")
    assert set(second) == {DIET, CHESS}
    assert second[DIET]["skink.milamem"] == _export(store)[DIET]["skink.milamem"]
    # The full copy made earlier can't bring it back either.
    assert "Biscuit" not in json.dumps(export_bundle(tmp_path / "copy"))


def test_sealing_an_imported_memory_leaves_out_its_message_too(store, tmp_path):
    copy = tmp_path / "copy"
    import_bundle(export_bundle(store), copy)
    assert _export(copy)[DIET]["skink.milamem"]["raw"]["content"] == MESSAGE

    def seen_by_a_peer() -> str:
        runtime = OmpRuntime(copy, _memory(copy))
        [diet] = [o for o in export_bundle(copy)["memories"] if o["body"] == DIET]
        found = runtime.lookup({"identifier": diet["identifier"], "origin": diet["origin"]})
        assert [r["memory"]["body"] for r in found["results"]] == [DIET]
        recalled = runtime.recall({"query": "vegetarian"})
        assert DIET in [r["memory"]["body"] for r in recalled["results"]]
        return json.dumps([found, recalled])

    assert "Biscuit" in seen_by_a_peer()
    _seal(copy, DOG)
    assert "Biscuit" not in seen_by_a_peer()

    after = _export(copy)
    assert set(after) == {DIET, CHESS}
    assert "Biscuit" not in json.dumps(export_bundle(copy))
    assert after[DIET]["skink.milamem"]["source_left_out"] == "sealed"
    assert after[CHESS]["skink.milamem"]["raw"]["content"] == "I play chess."


@pytest.mark.parametrize("repeat", [MESSAGE, DOG])
def test_the_raw_log_leaves_out_a_repeat_of_the_sealed_words(store, monkeypatch, repeat):
    """What the judge doesn't keep is only in the raw log."""
    no = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({"keep": False, "facts": []})))])
    monkeypatch.setattr(keep, "completion", lambda **_: no)
    memory = _memory(store)
    memory._retain_lifecycle.keep_judge = keep.KeepJudgeConfig(enabled=True, llm_model="client")
    memory.retain(content=repeat, metadata={PROVENANCE_META_KEY: USER_TURN})
    assert repeat in json.dumps(export_bundle(store)["skink.raw_log"])
    _seal(store, DOG)
    assert "Biscuit" not in json.dumps(export_bundle(store))


@pytest.mark.parametrize("later", ["older", "corrected", "older_with_log"])
def test_a_later_copy_identifies_the_source_of_an_existing_sibling(store, tmp_path, later):
    if later == "older_with_log":
        _memory(store).delete(MESSAGE)
    older = export_bundle(store)
    copy = tmp_path / "copy"
    sibling = _export(store)[DIET]
    import_bundle({**older, "memories": [sibling]}, copy)
    _seal(store, DOG)
    if later == "corrected":
        import_bundle(export_bundle(store), copy)
    else:
        import_bundle({**export_bundle(store), "memories": []}, copy)
        import_bundle(older, copy)
    assert "Biscuit" not in json.dumps(export_bundle(copy))
    found = OmpRuntime(copy, _memory(copy)).lookup({"identifier": sibling["identifier"], "origin": older["origin"]})
    assert DIET in json.dumps(found) and "Biscuit" not in json.dumps(found)


@pytest.mark.parametrize("transfer", [None, "fresh", "existing", "twice", "split", "null"])
def test_dedup_can_attach_a_local_message_to_an_imported_fact(store, tmp_path, transfer, monkeypatch):
    copy = tmp_path / "copy"
    dog = _export(store)[DOG]
    dog.pop("skink.milamem")
    if transfer == "null":
        dog["skink.milamem"] = None
    original = {**export_bundle(store), "memories": [dog]}
    import_bundle(original, copy)
    memory = build_memory_system("milamem", storage_dir=copy, llm="client", embedding="st:all-MiniLM-L6-v2")
    memory.retain(content=MESSAGE, metadata={PROVENANCE_META_KEY: USER_TURN})
    before = _export(copy)
    assert set(before) == {DOG, DIET}
    older = export_bundle(copy)
    if transfer:
        assert before[DOG]["skink.milamem"]["shared_source"] == [
            {"origin": older["origin"], "raw_id": before[DIET]["skink.milamem"]["raw"]["id"]}
        ]
        copy = tmp_path / "next"
        if transfer == "existing":
            import_bundle(original, copy)
        import_bundle(older, copy)
        if transfer == "twice":
            message = "I play chess and my dog is called Biscuit."
            monkeypatch.setitem(FACTS, message, [CHESS, DOG])
            memory = build_memory_system("milamem", storage_dir=copy, llm="client", embedding="st:all-MiniLM-L6-v2")
            memory.retain(content=message, metadata={PROVENANCE_META_KEY: USER_TURN})
            combined = _export(copy)
            assert set(combined) == {DOG, DIET, CHESS}
            assert len(combined[DOG]["skink.milamem"]["shared_source"]) == 2
            import_bundle(export_bundle(copy), tmp_path / "third")
            copy = tmp_path / "third"
    _seal(copy, DOG)
    assert _export(copy)[DIET]["skink.milamem"]["source_left_out"] == "sealed"
    assert "Biscuit" not in json.dumps(export_bundle(copy))
    if transfer:
        runtime = OmpRuntime(copy, _memory(copy))
        found = runtime.lookup({"identifier": before[DIET]["identifier"], "origin": older["origin"]})
        recalled = runtime.recall({"query": "vegetarian"})
        for result in (found, recalled):
            assert DIET in json.dumps(result) and "Biscuit" not in json.dumps(result)
        restored = tmp_path / "restored"
        import_bundle({**export_bundle(copy), "memories": []}, restored)
        if transfer == "split":
            for body in (DOG, DIET):
                import_bundle({**older, "memories": [before[body]]}, restored)
        else:
            import_bundle(older, restored)
        assert DIET in _export(restored)
        assert "Biscuit" not in json.dumps(export_bundle(restored))


@pytest.fixture
def repeated_fact_store(tmp_path, monkeypatch) -> Path:
    """A checked fact appears again in a second message with another fact."""
    first = "My dog is named Biscuit."
    facts = {first: [DOG], MESSAGE: [DIET, DOG]}

    def judged(**kwargs):
        asked = json.dumps(kwargs, default=str)
        extracted = next(value for said, value in facts.items() if said in asked)
        reply = json.dumps({"keep": True, "facts": extracted})
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))])

    monkeypatch.setattr(keep, "completion", judged)
    storage = tmp_path / "repeat"
    # Without a model, repeats aren't matched: both copies would be kept.
    memory = build_memory_system("milamem", storage_dir=storage, llm="client", embedding="st:all-MiniLM-L6-v2")
    for minute, said in enumerate(facts):
        memory.retain(said, metadata={PROVENANCE_META_KEY: {**USER_TURN, "at": f"2026-12-06T10:0{minute}:00Z"}})
    return storage


@pytest.mark.parametrize("change", ["forget", "edit"])
def test_recall_of_a_sibling_omits_the_old_words_after_a_list_change(repeated_fact_store, change):
    storage = repeated_fact_store

    def recall():
        return _handle_recall(_memory(storage), {"query": "vegetarian", "top_k": 10, "with_source": True})["memories"]

    before = recall()
    assert [(hit["content"], hit.get("checked")) for hit in before if hit["content"] == DOG] == [(DOG, True)]
    assert [hit.get("source") for hit in before if hit["content"] == DIET] == [MESSAGE]
    listed = MemoryList(storage)
    [dog] = [m for m in listed.list()["memories"] if m["content"] == DOG]
    if change == "forget":
        assert listed.forget(dog["id"]) == {"forgotten": True}
    else:
        changed = "The user's dog is called Waffle."
        assert listed.edit(dog["id"], changed, USER_TURN)["memory"]["content"] == changed
    [sibling] = [hit for hit in recall() if hit["content"] == DIET]
    assert "Biscuit" not in sibling.get("source", "")


@pytest.mark.parametrize("transfer", ["local", "import", "restore"])
def test_sealing_a_repeated_fact_omits_its_later_message(repeated_fact_store, tmp_path, transfer):
    storage = repeated_fact_store
    if transfer != "local":
        backup = export_bundle(storage)
        storage = tmp_path / transfer
        if transfer == "restore":
            storage.mkdir()
            (storage / "skink-origin").write_text(backup["origin"])
        import_bundle(backup, storage)
    before = export_bundle(storage)
    assert sorted(obj["body"] for obj in before["memories"]) == sorted([DOG, DIET])
    assert _export(storage)[DIET]["skink.milamem"]["raw"]["content"] == MESSAGE
    _seal(storage, DOG)
    after = export_bundle(storage)
    assert [obj["body"] for obj in after["memories"]] == [DIET]
    assert "Biscuit" not in json.dumps(after)


CHANGED = "forgotten_or_changed"
WAFFLE = "The user's dog is called Waffle."


def _canonical(storage: Path) -> list[dict]:
    return json.loads((storage / "canonical.json").read_text())["records"]


def _saved_before(storage: Path) -> None:
    """The store as the last release wrote it: no note of repeats."""
    path = storage / "canonical.json"
    held = json.loads(path.read_text())
    for record in held["records"]:
        del record["metadata"][keep.SOURCES_META_KEY]
    path.write_text(json.dumps(held))


def _change(storage: Path, change: str) -> None:
    listed = MemoryList(storage)
    [dog] = [m for m in listed.list()["memories"] if m["content"] == DOG]
    if change == "forget":
        assert listed.forget(dog["id"]) == {"forgotten": True}
    else:
        assert listed.edit(dog["id"], WAFFLE, USER_TURN)["memory"]["content"] == WAFFLE


def test_a_fact_notes_each_message_it_came_from_and_no_words(repeated_fact_store):
    raw = {r["content"]: r["id"] for r in json.loads((repeated_fact_store / "raw.json").read_text())["records"]}
    noted = {r["content"]: r["metadata"][keep.SOURCES_META_KEY] for r in _canonical(repeated_fact_store)}
    assert noted == {DOG: [raw["My dog is named Biscuit."], raw[MESSAGE]], DIET: [raw[MESSAGE]]}


@pytest.mark.parametrize("transfer", ["local", "import", "restore"])
@pytest.mark.parametrize("change", ["forget", "edit"])
def test_a_backup_marks_a_message_with_forgotten_or_changed_words(repeated_fact_store, tmp_path, change, transfer):
    storage = repeated_fact_store
    assert CHANGED not in json.dumps(export_bundle(storage))
    _change(storage, change)
    if transfer != "local":
        backup = export_bundle(storage)
        storage = tmp_path / transfer
        if transfer == "restore":
            storage.mkdir()
            (storage / "skink-origin").write_text(backup["origin"])
        import_bundle(backup, storage)
        hits = _handle_recall(_memory(storage), {"query": "vegetarian", "top_k": 10, "with_source": True})["memories"]
        assert all("Biscuit" not in hit.get("source", "") for hit in hits)
    held = _export(storage)[DIET]["skink.milamem"]
    assert held["raw"]["content"] == MESSAGE
    assert held["source_contains"] == CHANGED


def test_undoing_forget_takes_the_mark_off_the_message(repeated_fact_store):
    listed = MemoryList(repeated_fact_store)
    [dog] = [m for m in listed.list()["memories"] if m["content"] == DOG]
    listed.forget(dog["id"])
    assert listed.restore(dog["id"])["memory"]["content"] == DOG
    hits = _handle_recall(_memory(repeated_fact_store), {"query": "vegetarian", "top_k": 10, "with_source": True})["memories"]
    assert [hit.get("source") for hit in hits if hit["content"] == DIET] == [MESSAGE]
    assert CHANGED not in json.dumps(export_bundle(repeated_fact_store))


@pytest.mark.parametrize("change", ["forget", "edit", "seal"])
def test_a_fact_saved_before_repeats_were_noted_keeps_its_message_back(repeated_fact_store, change):
    """Nobody can say what else the message held, so any change counts."""
    storage = repeated_fact_store
    _saved_before(storage)
    assert _export(storage)[DIET]["skink.milamem"]["raw"]["content"] == MESSAGE
    if change == "seal":
        _seal(storage, DOG)
        assert "Biscuit" not in json.dumps(export_bundle(storage))
    else:
        _change(storage, change)
        assert _export(storage)[DIET]["skink.milamem"]["source_contains"] == CHANGED
    hits = _handle_recall(_memory(storage), {"query": "vegetarian", "top_k": 10, "with_source": True})["memories"]
    assert all("Biscuit" not in hit.get("source", "") for hit in hits)


@pytest.mark.parametrize("noted", [True, False], ids=["noted", "saved_before"])
def test_sealing_a_fact_omits_a_message_that_only_repeated_it(tmp_path, monkeypatch, noted):
    first, again = "My dog is named Biscuit.", "Biscuit is what my dog is called."

    def judged(**kwargs):
        reply = json.dumps({"keep": True, "facts": [DOG]})
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))])

    monkeypatch.setattr(keep, "completion", judged)
    storage = tmp_path / "only"
    memory = build_memory_system("milamem", storage_dir=storage, llm="client", embedding="st:all-MiniLM-L6-v2")
    for minute, said in enumerate([first, again]):
        memory.retain(said, metadata={PROVENANCE_META_KEY: {**USER_TURN, "at": f"2026-12-06T10:0{minute}:00Z"}})
    if not noted:
        _saved_before(storage)
    assert again in json.dumps(export_bundle(storage))
    _seal(storage, DOG)
    assert "Biscuit" not in json.dumps(export_bundle(storage))


def _say(storage: Path, monkeypatch, said: dict[str, list[str]]) -> None:
    """Types each message in turn; the scripted model finds those facts in it."""
    def judged(**kwargs):
        asked = json.dumps(kwargs, default=str)
        facts = next(facts for message, facts in said.items() if message in asked)
        reply = json.dumps({"keep": bool(facts), "facts": facts})
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))])

    monkeypatch.setattr(keep, "completion", judged)
    monkeypatch.setattr(
        same_thing, "judge_same_thing",
        lambda model, new, earlier: [i for i, content in enumerate(earlier) if "Biscuit" in new and "Biscuit" in content],
    )
    memory = build_memory_system("milamem", storage_dir=storage, llm="client", embedding="st:all-MiniLM-L6-v2")
    for minute, message in enumerate(said):
        memory.retain(message, metadata={PROVENANCE_META_KEY: {**USER_TURN, "at": f"2026-12-06T10:0{minute}:00Z"}})


@pytest.mark.parametrize("change", ["forget", "edit", "seal"])
def test_a_question_that_was_not_kept_is_marked_or_left_out(tmp_path, monkeypatch, change):
    storage, question = tmp_path / "question", "What was my dog Biscuit like last week?"
    _say(storage, monkeypatch, {"My dog is named Biscuit.": [DOG], question: []})
    [asked] = [item for item in export_bundle(storage)["skink.raw_log"] if item["content"] == question]
    assert "source_contains" not in asked
    if change == "seal":
        _seal(storage, DOG)
        assert "Biscuit" not in json.dumps(export_bundle(storage))
        return
    _change(storage, change)
    [asked] = [item for item in export_bundle(storage)["skink.raw_log"] if item["content"] == question]
    assert asked["source_contains"] == CHANGED


CAT, ASKED = "The user has a cat.", "The user asked to forget that their dog is called Biscuit."
REQUEST = "Forget that my dog is called Biscuit. I have a cat."


@pytest.fixture
def asked_to_forget(tmp_path, monkeypatch) -> Path:
    """One message asks to forget a fact, and says something new."""
    storage = tmp_path / "asked"
    _say(storage, monkeypatch, {"My dog is named Biscuit.": [DOG], REQUEST: [ASKED, CAT]})
    assert [r["content"] for r in _canonical(storage) if "skink/forgotten" in r["metadata"]] == [DOG]
    return storage


def _cat_source(storage: Path) -> str | None:
    hits = _handle_recall(_memory(storage), {"query": "cat", "top_k": 10, "with_source": True})["memories"]
    [cat] = [hit for hit in hits if hit["content"] == CAT]
    return cat.get("source")


@pytest.mark.parametrize("transfer", ["local", "import", "restore"])
def test_the_message_that_asked_to_forget_is_kept_back(asked_to_forget, tmp_path, transfer):
    storage = asked_to_forget
    if transfer != "local":
        backup = export_bundle(storage)
        # As the last release wrote it: the link must do, without the mark.
        for obj in backup["memories"]:
            obj["skink.milamem"].pop("source_contains", None)
        storage = tmp_path / transfer
        if transfer == "restore":
            storage.mkdir()
            (storage / "skink-origin").write_text(backup["origin"])
        import_bundle(backup, storage)
    assert _cat_source(storage) is None
    held = _export(storage)[CAT]["skink.milamem"]
    assert (held["raw"]["content"], held["source_contains"]) == (REQUEST, CHANGED)
    _seal(storage, DOG)
    assert _cat_source(storage) is None
    exported = _export(storage)
    assert "Biscuit" not in json.dumps(exported[CAT])
    assert exported[ASKED]["skink.milamem"]["raw"] is None


def test_an_older_copy_doesnt_bring_back_the_message_that_asked(asked_to_forget, tmp_path):
    older = export_bundle(asked_to_forget)
    _seal(asked_to_forget, DOG)
    copy = tmp_path / "copy"
    import_bundle({**export_bundle(asked_to_forget), "memories": []}, copy)  # only the tombstone
    import_bundle(older, copy)
    assert "Biscuit" not in json.dumps(_export(copy)[CAT])


def test_undoing_forget_brings_back_the_message_that_asked(asked_to_forget):
    [dog] = [r["id"] for r in _canonical(asked_to_forget) if r["content"] == DOG]
    assert MemoryList(asked_to_forget).restore(dog)["memory"]["content"] == DOG
    assert _cat_source(asked_to_forget) == REQUEST
    assert CHANGED not in json.dumps(export_bundle(asked_to_forget))


def test_an_unrelated_message_stays_when_repeats_were_noted(store):
    _change(store, "forget")
    hits = _handle_recall(_memory(store), {"query": "chess", "top_k": 10, "with_source": True})["memories"]
    assert [hit.get("source") for hit in hits if hit["content"] == CHESS] == ["I play chess."]
    assert "source_contains" not in _export(store)[CHESS]["skink.milamem"]


def test_recall_makes_no_store_name(repeated_fact_store):
    _handle_recall(_memory(repeated_fact_store), {"query": "vegetarian", "top_k": 10, "with_source": True})
    assert not (repeated_fact_store / "skink-origin").exists()


def test_raw_log_after_two_imports(store, tmp_path):
    _memory(store).delete(MESSAGE)
    middle, copy = tmp_path / "middle", tmp_path / "copy"
    import_bundle(export_bundle(store), middle)
    import_bundle(export_bundle(middle), copy)
    assert MESSAGE in json.dumps(export_bundle(copy)["skink.raw_log"])
    _seal(copy, DOG)
    assert "Biscuit" not in json.dumps(export_bundle(copy))


def test_an_older_copy_doesnt_bring_the_message_in_with_the_others(store, tmp_path):
    older = export_bundle(store)
    _seal(store, DOG)
    copy = tmp_path / "copy"
    import_bundle({**export_bundle(store), "memories": []}, copy)  # only the tombstone
    outcomes = [entry["outcome"] for entry in import_bundle(older, copy)]
    assert sorted(outcomes) == ["accepted", "accepted", "omitted"]
    assert set(_export(copy)) == {DIET, CHESS}
    assert "Biscuit" not in json.dumps(export_bundle(copy))


def test_a_backup_restored_into_an_empty_store_seals_the_same_way(store, tmp_path):
    full, restored = export_bundle(store), tmp_path / "restored"
    restored.mkdir()
    (restored / "skink-origin").write_text(full["origin"])
    import_bundle(full, restored)
    _seal(restored, DOG)
    assert set(_export(restored)) == {DIET, CHESS}
    assert "Biscuit" not in json.dumps(export_bundle(restored))


def test_importing_the_shortened_export_again_changes_nothing(store, tmp_path):
    copy = tmp_path / "copy"
    import_bundle(export_bundle(store), copy)
    _seal(store, DOG)
    for _ in range(2):
        receipt = import_bundle(export_bundle(store), copy)
        assert [entry["outcome"] for entry in receipt[1:]] == ["unchanged"] * 2
    assert "Biscuit" not in json.dumps(export_bundle(copy))


def test_sealing_one_revision_leaves_out_the_message_it_came_from(store):
    """The new wording stays; the old one, and its message, don't go out."""
    listed = MemoryList(store)
    [dog] = [m for m in listed.list()["memories"] if m["content"] == DOG]
    old = _export(store)[DOG]
    listed.edit(dog["id"], "The user's dog is called Waffle.", USER_TURN, lambda _: True)
    request = {"identifier": old["identifier"], "rev": old["rev"], "reason": "user_request"}
    assert OmpRuntime(store, _memory(store)).forget(request) == {"receipt": {"outcome": "forgotten"}}
    assert set(_export(store)) == {DIET, CHESS, "The user's dog is called Waffle."}
    assert "Biscuit" not in json.dumps(export_bundle(store))


def test_recall_doesnt_return_the_message_beside_the_others(store):
    def sources() -> dict[str, str | None]:
        found = _handle_recall(_memory(store), {"query": "vegetarian dog chess", "top_k": 10, "with_source": True})
        return {entry["content"]: entry.get("source") for entry in found["memories"]}

    assert sources() == {DIET: MESSAGE, DOG: MESSAGE, CHESS: "I play chess."}
    _seal(store, DOG)
    assert sources() == {DIET: None, CHESS: "I play chess."}


def test_another_stores_tombstone_doesnt_remove_a_message_from_here(store, tmp_path):
    """The same words in another store are that store's to seal, not ours."""
    other = tmp_path / "other"
    import_bundle({**export_bundle(store), "origin": "skink:somewhere-else"}, other)
    memory = _memory(other)
    memory._retain_lifecycle.keep_judge = keep.KeepJudgeConfig(enabled=True, llm_model="client")
    memory.retain(content=MESSAGE, metadata={PROVENANCE_META_KEY: USER_TURN})
    here = [record["id"] for record in json.loads((other / "raw.json").read_text())["records"] if record["content"] == MESSAGE]
    assert here, "this store has the message itself"
    [foreign] = [o for o in export_bundle(store)["memories"] if o["body"] == DOG]
    import_bundle(
        {"protocol_version": "0.6.1", "profiles": ["minimal"], "origin": "skink:somewhere-else", "memories": [],
         "tombstones": [{"identifier": foreign["identifier"], "forgotten_at": "2026-12-07T10:00:00Z"}]},
        other,
    )
    assert here[0] in json.dumps(export_bundle(other))

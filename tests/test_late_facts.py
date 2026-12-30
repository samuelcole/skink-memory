"""A message that arrives late is saved as of when it was typed (SKK-569).

With several tasks at once, a slow AI can finish a message after a newer one was
saved. What it says counts, but never against anything said, corrected,
forgotten or restored since. Everyone here is made up; the models are scripted.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import anyio
import mcp.types as types
import pytest

from skink_memory.engine import consolidation, forgotten, same_thing
from skink_memory.engine.consolidation import ConsolidationVerdict
from skink_memory.engine.design.retain import lifecycle as retain_lifecycle
from skink_memory.engine.keep import CHECKED_META_KEY, CHECKED_ONLY, DERIVED_FROM_META_KEY, KeepJudgeConfig
from skink_memory.engine.same_thing import NEWS_ABOUT_META_KEY
from skink_memory.memory_list import MemoryList

from conftest import mcp_client
from test_forget_on_request import (  # noqa: F401
    ARBOR, BANK, DEBT, FORGET_ANN, FORGET_DEBT, FORGET_JOB, FORGET_JULIE, JOB, PARTY, SISTER, SMITH, Memory, late,
    memory,
)

ANNA = "The user's sister is Anna."
JULIE = "The user's sister is Julie."
MARIA = "The user's sister is Maria."


@pytest.fixture(autouse=True)
def replaces(memory: Memory, monkeypatch: pytest.MonkeyPatch) -> dict[str, set[str]]:
    """Which memories each one replaces, by its text. The newer comes first."""
    pairs: dict[str, set[str]] = {}

    def judge(config, records):
        new, old = records
        conflict = old.content in pairs.get(new.content, ())
        return ConsolidationVerdict(relationship="conflict" if conflict else "related", canonical_id=new.id)

    monkeypatch.setattr(consolidation, "judge_cluster", judge)
    return pairs


def stored(memory: Memory) -> list[dict]:
    return json.loads((memory.folder / "canonical.json").read_text())["records"]


def one(memory: Memory, content: str) -> dict:
    return next(r for r in stored(memory) if r["content"] == content)


def files(memory: Memory) -> dict[str, str]:
    return {p.name: p.read_text() for p in memory.folder.glob("*.json")}


def newest_first(memory: Memory) -> list[str]:
    return [m["content"] for m in MemoryList(memory.folder).list()["memories"]]


def test_a_late_correction_counts_from_when_it_was_typed(memory: Memory, late, replaces) -> None:
    replaces[JULIE] = {ANNA}
    memory.say(ANNA)
    memory.day = 2
    memory.say(JOB)
    late(2, "Actually, my sister is Julie, not Anna", [JULIE])
    assert set(memory.recalled()) == {JOB, JULIE}
    assert one(memory, ANNA)["superseded_by"] == one(memory, JULIE)["id"]
    assert one(memory, JULIE)["metadata"]["skink/provenance"]["at"].startswith("2026-11-02")
    # In the order things were said, in the list and in the store.
    assert newest_first(memory) == [JOB, JULIE]
    assert [r["content"] for r in stored(memory)] == [ANNA, JULIE, JOB]


def test_a_late_fact_is_linked_to_what_came_before_only(memory: Memory, late) -> None:
    new_job = "The user started at a museum."
    memory.about[new_job] = {JOB, BANK}
    memory.say(JOB)
    memory.day = 2
    memory.say(BANK)
    late(2, "I started at a museum", [new_job])
    assert one(memory, new_job)["metadata"][NEWS_ABOUT_META_KEY] == [one(memory, JOB)["id"]]


def test_a_late_correction_loses_to_a_newer_one(memory: Memory, late, replaces) -> None:
    """As if all three had arrived in order; the first doesn't come back."""
    replaces.update({MARIA: {ANNA, JULIE}, JULIE: {ANNA, MARIA}})
    memory.say(ANNA)
    memory.day = 2
    memory.say(MARIA)
    late(2, "Actually, my sister is Julie", [JULIE])
    assert memory.recalled() == {MARIA: False}
    assert one(memory, JULIE)["superseded_by"] == one(memory, MARIA)["id"]


def test_the_first_does_not_come_back_with_the_late_one(memory: Memory, late, replaces) -> None:
    """The late one replaces it, and is replaced in turn."""
    replaces.update({JULIE: {ANNA}, MARIA: {JULIE}})
    memory.say(ANNA)
    memory.day = 2
    memory.say(MARIA)
    late(2, "Actually, my sister is Julie", [JULIE])
    assert memory.recalled() == {MARIA: False}


def test_newer_news_leads_a_late_fact(memory: Memory, late) -> None:
    """Both stay, and the rest of the message isn't touched."""
    hired = "The user started at a museum."
    memory.about[hired] = {JOB}
    memory.day = 2
    memory.say(hired)
    late(1, "I'm job hunting. My sister lives in Porto.", [JOB, SISTER])
    assert one(memory, hired)["metadata"][NEWS_ABOUT_META_KEY] == [one(memory, JOB)["id"]]
    found = [json.loads(text)["content"] for text, _ in memory.engine.recall_scored("anything?", 10)]
    assert set(found) == {hired, JOB, SISTER} and found.index(hired) < found.index(JOB)


def test_a_late_fact_does_not_bring_back_what_was_replaced(memory: Memory, late, replaces) -> None:
    """Word for word what a newer message corrected; no model is needed."""
    replaces[MARIA] = {ANNA}
    memory.say(ANNA)
    memory.day = 2
    memory.say(MARIA)
    assert late(2, "my sister is Anna", [ANNA]) == retain_lifecycle.TOO_LATE
    assert set(memory.recalled()) == {MARIA}


def test_nor_what_was_reworded_in_the_list(memory: Memory, late) -> None:
    memory.say(ANNA)
    provenance = {"source": "user_turn", "at": "2026-11-05T00:00:00Z"}
    MemoryList(memory.folder).edit(one(memory, ANNA)["id"], MARIA, provenance)
    assert late(3, "my sister is Anna", [ANNA]) == retain_lifecycle.TOO_LATE
    assert set(memory.recalled()) == {MARIA}


def forget(memory: Memory, how: str, day: int = 5) -> None:
    """PARTY, on that day or, in the list, now."""
    if how == "asked":
        memory.day = day
        memory.say(FORGET_JULIE)
    elif how == "list":
        MemoryList(memory.folder).forget(one(memory, PARTY)["id"])
    else:
        store = memory.engine._load_canonical_store()
        at = datetime.now(timezone.utc).timestamp()
        store.records[0] = store.records[0].model_copy(update={"status": "deleted", "deleted_at": at})
        memory.engine._save_canonical_store(store)


@pytest.mark.parametrize("how", ["asked", "list", "deleted"])
def test_nothing_forgotten_since_comes_back(memory: Memory, late, how: str) -> None:
    memory.say(PARTY)
    forget(memory, how)
    before = files(memory)
    assert late(4, PARTY, [PARTY]) == retain_lifecycle.TOO_LATE
    assert files(memory) == before
    # In other words: no model sees what's forgotten, but they're alike.
    other = "Someone the user knows will be at Tom's."
    # After a typed request the model is asked, and here it says no.
    late(4, "She'll be at Tom's", [other])
    assert memory.recalled()[other] is (how != "asked")
    assert (other in newest_first(memory)) is (how == "asked")


def test_a_newer_request_reaches_a_late_fact_and_no_more(memory: Memory, late, monkeypatch) -> None:
    """By name or by the model, and what else the message says stays."""
    memory.day = 4
    memory.say(FORGET_JULIE, FORGET_JOB)
    assert not one(memory, FORGET_JOB)['metadata'].get(forgotten.MATCHED_FORGET)
    late(3, "Julie's at Tom's. I'm job hunting. My sister lives in Porto.", [PARTY, JOB, SISTER])
    for request in (FORGET_JULIE, FORGET_JOB):
        assert one(memory, request)['metadata'].get(forgotten.MATCHED_FORGET) is True
    recalled = memory.recalled()
    assert (recalled[PARTY], recalled[JOB], recalled[SISTER]) == (True, True, False)
    assert one(memory, JOB)["metadata"][forgotten.FORGOTTEN_META_KEY]["at"].startswith("2026-11-06")
    assert one(memory, FORGET_JOB)["metadata"][NEWS_ABOUT_META_KEY] == [one(memory, JOB)["id"]]


def test_an_older_request_does_not_reach_it(memory: Memory, late) -> None:
    memory.say(PARTY, FORGET_JULIE)
    memory.day = 5
    memory.say(BANK)
    late(4, PARTY, [PARTY])
    assert memory.recalled()[PARTY] is False


def test_forgetting_something_else_in_the_list_leaves_it(memory: Memory, late, monkeypatch) -> None:
    memory.say(PARTY)
    forget(memory, "list")
    monkeypatch.setattr(type(memory.engine), "_likeness", lambda self, texts, records: [0.2] * len(records))
    late(4, "my sister lives in Porto", [SISTER])
    assert memory.recalled() == {PARTY: True, SISTER: False}


@pytest.fixture
def silent(memory: Memory, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """No model answers whether a request to forget is about something, while
    there's anything in the list this returns."""
    reasons = ["no client model"]
    answers = same_thing.judge_same_thing

    def judge(*asked: object) -> list[int]:
        if reasons:
            raise RuntimeError(reasons[0])
        return answers(*asked)

    monkeypatch.setattr(same_thing, "judge_same_thing", judge)
    return reasons


@pytest.mark.parametrize("fact, forgotten_since", [(JOB, True), (SISTER, False)])
def test_when_nobody_can_tell_whether_it_was_forgotten_its_asked_again(
    memory: Memory, late, silent, fact: str, forgotten_since: bool
) -> None:
    memory.day = 4
    memory.say(FORGET_JOB)
    before = files(memory)
    for _ in range(3):  # as often as Skink's app tries
        assert late(3, "a late message", [fact]) == retain_lifecycle.NOT_JUDGED
        after = files(memory)
        assert {name: after[name] for name in before} == before
        assert not any(fact in text or "a late message" in text for text in after.values()), "nobody may try again"
    silent.clear()
    late(3, "a late message", [fact])
    assert memory.recalled()[fact] is forgotten_since
    assert (fact in newest_first(memory)) is not forgotten_since


def test_a_name_needs_no_answer(memory: Memory, late, silent) -> None:
    memory.day = 4
    memory.say(FORGET_JOB, FORGET_JULIE)
    late(3, PARTY, [PARTY])
    assert memory.recalled()[PARTY] is True


def test_a_late_request_to_forget_never_waits_for_an_answer(memory: Memory, late, silent) -> None:
    """Skink's app gives a message up after a few tries, and this mustn't go
    with it. What else it says is kept too, and not brought up."""
    memory.say(PARTY)
    memory.day = 5
    memory.say(FORGET_JOB)
    late(3, "I'm job hunting. Forget Julie.", [JOB, FORGET_JULIE])
    assert memory.recalled() == {PARTY: True, FORGET_JOB: False, JOB: True, FORGET_JULIE: False}


def test_a_mark_is_never_dated_before_what_was_said(memory: Memory) -> None:
    """The clock was set back."""
    provenance = {"source": "user_turn", "at": "2199-01-01T00:00:00Z"}
    memory.engine.retain(PARTY, metadata={"skink/provenance": provenance})
    forget(memory, "list")
    assert one(memory, PARTY)["metadata"][forgotten.FORGOTTEN_META_KEY]["at"].startswith("2199-01-01")


def test_milliseconds_count(memory: Memory, late) -> None:
    ats = {FORGET_JULIE: "2026-11-05T00:00:00.500Z"}
    memory.engine.retain(FORGET_JULIE, metadata={"skink/provenance": {"source": "user_turn", "at": ats[FORGET_JULIE]}})
    late(5, PARTY, [PARTY])
    assert memory.recalled()[PARTY] is True


def test_forgotten_twice_and_said_in_between_stays_forgotten(memory: Memory, late) -> None:
    """The second request is newer than the late repeat, though the memory was
    marked by the first."""
    memory.say(PARTY)  # day 1
    memory.say(FORGET_JULIE)  # day 2
    memory.day = 3
    memory.say(FORGET_JULIE)  # day 4
    late(3, PARTY, [PARTY])
    assert memory.recalled()[PARTY] is True
    assert PARTY not in newest_first(memory)


def test_forgotten_in_the_list_after_an_older_request_stays_forgotten(memory: Memory, late) -> None:
    """The newest request to forget is the one made in the list. An older one,
    typed, comes late, and then so does what was said between the two."""
    memory.say(PARTY)
    forget(memory, "list")  # now, which is after every day here
    late(2, FORGET_JULIE, [FORGET_JULIE])
    late(3, PARTY, [PARTY])
    assert memory.recalled()[PARTY] is True
    assert PARTY not in newest_first(memory)


def test_forgotten_before_and_said_again_late_counts(memory: Memory, late, monkeypatch) -> None:
    memory.say(PARTY)
    store = memory.engine._load_canonical_store()
    marked = {**store.records[0].metadata, forgotten.FORGOTTEN_META_KEY: {"at": "2026-11-02T00:00:00Z"}}
    store.records[0] = store.records[0].model_copy(update={"metadata": marked})
    memory.engine._save_canonical_store(store)
    memory.day = 5
    memory.say(SISTER)
    late(4, PARTY, [PARTY])
    assert memory.recalled() == {PARTY: False, SISTER: False}


def test_a_late_correction_loses_to_what_was_restored_since(memory: Memory, late, replaces) -> None:
    replaces.update({JULIE: {ANNA}, ANNA: {JULIE}})
    memory.say(ANNA)
    listed = MemoryList(memory.folder)
    listed.forget(one(memory, ANNA)["id"])
    listed.restore(one(memory, ANNA)["id"])
    late(3, "my sister is Julie", [JULIE])
    assert memory.recalled() == {ANNA: False}


def test_a_restored_memory_is_never_replaced_by_a_late_one(memory: Memory, late, replaces) -> None:
    """Nor led by it, whatever the model says."""
    replaces[JULIE] = {ANNA}
    memory.about.update({JULIE: {ANNA}, ANNA: {JULIE}})
    memory.say(ANNA)
    listed = MemoryList(memory.folder)
    listed.forget(one(memory, ANNA)["id"])
    listed.restore(one(memory, ANNA)["id"])
    late(3, "my sister is Julie", [JULIE])
    assert one(memory, ANNA)["status"] == "active"
    # Only the retired Settings receipt still links to the original memory.
    linked = [r for r in stored(memory) if r["metadata"].get(NEWS_ABOUT_META_KEY)]
    assert [(r["content"], r["status"]) for r in linked] == [(forgotten.LIST_REQUEST, "deleted")]


def test_an_online_ai_is_not_shown_what_is_unchecked(memory: Memory, late, monkeypatch) -> None:
    """A request it can't see may be about anything."""
    memory.day = 2
    memory.say(MARIA)
    for module, name in ((same_thing, "judge_same_thing"), (consolidation, "judge_cluster")):
        monkeypatch.setattr(module, name, lambda *_: pytest.fail("shown"))
    token = CHECKED_ONLY.set(True)
    try:
        late(1, "my sister is Julie", [JULIE])
        assert [r["status"] for r in stored(memory)] == ["active", "active"]
        memory.engine._retain_lifecycle.keep_judge = KeepJudgeConfig(enabled=False)
        shown: list = []
        monkeypatch.setattr(same_thing, "judge_same_thing", lambda model, new, old: shown.extend([new, *old]) or [])
        monkeypatch.setattr(
            consolidation, "judge_cluster",
            lambda config, records: shown.extend(r.content for r in records)
            or ConsolidationVerdict(relationship="related"),
        )
        memory.say(FORGET_JOB)
        shown.clear()
        late(2, "I have an interview", [BANK])
        assert not {MARIA, FORGET_JOB} & set(shown)
    finally:
        CHECKED_ONLY.reset(token)
    assert memory.recalled()[BANK] is True


def test_sent_twice_it_is_saved_once(memory: Memory, late) -> None:
    """Stopped too late, and written up in other words the second time."""
    late(2, "my sister is Julie", [JULIE], is_late=False)
    memory.engine._retain_lifecycle.keep_judge = KeepJudgeConfig(enabled=False)
    memory.day = 3
    memory.say(JOB)
    before = files(memory)
    assert late(2, "my sister is Julie", ["Julie is the user's sister."]) == retain_lifecycle.TOO_LATE
    assert files(memory) == before


def test_said_since_in_the_same_words_keeps_the_newer_time(memory: Memory, late) -> None:
    memory.day = 4
    memory.say(JOB)
    late(2, "I'm job hunting", [JOB])
    assert [r["metadata"]["skink/provenance"]["at"] for r in stored(memory)] == ["2026-11-05T00:00:00Z"]


def test_consolidation_goes_by_when_it_was_said(memory: Memory, late, monkeypatch) -> None:
    memory.say(ANNA)
    memory.day = 2
    memory.say(MARIA)
    late(2, "my sister is Julie", [JULIE])
    asked: list = []
    monkeypatch.undo()
    store = memory.engine._load_canonical_store()
    numbers = consolidation.in_order(store.records)
    assert [r.content for r in numbers] == [ANNA, JULIE, MARIA]
    monkeypatch.setattr(
        consolidation.model_calls, "completion",
        lambda **kw: asked.append(kw["messages"][1]["content"]) or (_ for _ in ()).throw(RuntimeError()),
    )
    with pytest.raises(RuntimeError):
        consolidation.judge_cluster(memory.engine.config.consolidation, store.records)
    said = {line.split("content=")[1].strip("'\""): int(line.split("sequence=")[1].split()[0])
            for line in asked[0].splitlines()[1:]}
    assert said[ANNA] < said[JULIE] < said[MARIA]


def test_a_late_message_that_repeats_an_unchecked_memory(memory: Memory, late, replaces) -> None:
    """Its own time counts for the rest of it, not the repeated memory's."""
    replaces[JULIE] = {MARIA}
    memory.say(JOB)
    memory.day = 3
    memory.say(MARIA)
    late(2, "I'm job hunting, my sister is Julie", [JOB, JULIE])
    assert one(memory, JOB)["metadata"][CHECKED_META_KEY] is True
    assert [r["content"] for r in stored(memory)] == [JOB, JULIE, MARIA]
    assert one(memory, MARIA)["status"] == "active"


def test_a_page_read_since_does_not_stand_in_the_way(memory: Memory, late) -> None:
    memory.about[MARIA] = {JULIE}
    memory.day = 2
    memory.say(MARIA, source="observed")
    late(1, "my sister is Julie", [JULIE])
    assert set(memory.recalled()) == {MARIA, JULIE}


def test_a_request_counts_though_it_was_deleted_itself(memory: Memory, late, monkeypatch) -> None:
    """By name: a model isn't shown what was deleted."""
    memory.day = 4
    memory.say(FORGET_JULIE)
    store = memory.engine._load_canonical_store()
    store.records[0] = store.records[0].model_copy(update={"status": "deleted", "deleted_at": 1.0})
    memory.engine._save_canonical_store(store)
    monkeypatch.setattr(same_thing, "judge_same_thing", lambda *_: pytest.fail("shown"))
    late(3, PARTY, [PARTY])
    assert memory.recalled() == {PARTY: True}


async def test_overtaken_while_waiting(tmp_path) -> None:
    """From two tasks at the same moment: the client couldn't know which would
    be handled first, so neither is flagged. A page read meanwhile isn't lost."""
    def said(content: str, at: str, source: str = "user_turn"):
        provenance = {"source": source, "chat_id": at, "at": f"2026-12-01T10:{at}.000Z", "site": None, "fragment": None}
        if source != "user_turn":
            provenance["site"] = "https://example.org"
        return session.call_tool("retain", {"content": content}, meta={"skink/provenance": provenance})

    asking = anyio.Event()

    async def answer(context, params):
        text = params.messages[0].content.text
        if "Message:" in text:
            if "Hold on" in text:
                asking.set()
                await anyio.sleep(1)
            keep = "Hold on" not in text
            fact = {"Karl": "The user asked to forget Karl." if "Forget" in text else "Karl is a baker." if "again" in text else "Karl is a vet."}
            reply = {"keep": keep, "facts": [fact["Karl"]] if keep else [], "secrets": []}
        else:
            reply = {"relationship": "related", "new_is_about": "", "something_else": [], "still_true": [], "changed": []}
        return types.CreateMessageResult(
            role="assistant", content=types.TextContent(type="text", text=json.dumps(reply)), model="test"
        )

    async with mcp_client(backend="milamem", storage=tmp_path, llm="client", sampling_callback=answer) as session:
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(said, "Hold on", "00:00")
            await asking.wait()
            tasks.start_soon(said, "Forget Karl", "03:00")
            await anyio.sleep(0.2)
            tasks.start_soon(said, "Karl is a vet", "02:00")
            tasks.start_soon(said, "The museum opens at nine.", "01:00", "observed")
        # Also when the newer one was done before this one was sent.
        await said("Karl is a vet, again", "02:30")
        records = json.loads((tmp_path / "canonical.json").read_text())["records"]
    marked = {r["content"]: forgotten.FORGOTTEN_META_KEY in r["metadata"] for r in records}
    assert marked == {"The user asked to forget Karl.": False, "Karl is a vet.": True, "Karl is a baker.": True, "The museum opens at nine.": False}


def test_a_late_request_marks_what_it_states_itself(memory: Memory, late, monkeypatch) -> None:
    """As of when it was typed, and no model compares it with what came since."""
    memory.day = 4
    memory.say(JOB)
    monkeypatch.setattr(same_thing, "judge_same_thing", lambda *args: DEBT in str(args) and pytest.fail("shown"))
    late(3, "Forget that I'm in debt.", [DEBT, FORGET_DEBT])
    assert memory.recalled() == {JOB: False, DEBT: True, FORGET_DEBT: False}
    assert one(memory, DEBT)["metadata"][forgotten.FORGOTTEN_META_KEY]["at"].startswith("2026-11-03")


@pytest.mark.parametrize("times", [1, 2])
def test_a_late_request_leaves_what_was_said_again_since(memory: Memory, late, times) -> None:
    memory.day = 4
    memory.say(DEBT)
    for _ in range(times):
        late(3, "Forget that I'm in debt.", [DEBT, FORGET_DEBT])
        assert memory.recalled() == {DEBT: False, FORGET_DEBT: False}


def test_a_late_request_marks_what_was_said_before(memory: Memory, late) -> None:
    memory.say(DEBT)
    memory.day = 4
    memory.say(JOB)
    late(3, "Forget that I'm in debt.", [DEBT, FORGET_DEBT])
    assert memory.recalled() == {JOB: False, DEBT: True, FORGET_DEBT: False}


@pytest.mark.parametrize("times", [1, 2])
def test_a_late_request_leaves_what_was_restored_since(memory: Memory, late, times) -> None:
    memory.say(DEBT)
    listed = MemoryList(memory.folder)
    listed.forget(one(memory, DEBT)["id"])
    listed.restore(one(memory, DEBT)["id"])
    for _ in range(times):
        late(2, "Forget that I'm in debt.", [DEBT, FORGET_DEBT])
        assert memory.recalled() == {DEBT: False, FORGET_DEBT: False}


def test_a_late_paraphrase_gets_the_time_it_was_forgotten_in_the_list(memory: Memory, late) -> None:
    """A late request names the first one, which was forgotten in the list after
    it. The paraphrase that comes next was forgotten then too, not only when
    the request was typed, so saying it again before that changes nothing."""
    other = "Julie will be at Tom's party."
    memory.say(PARTY)
    forget(memory, "list")
    late(3, FORGET_JULIE, [FORGET_JULIE])
    late(2, other, [other])
    marks = [one(memory, content)["metadata"][forgotten.FORGOTTEN_META_KEY]["at"] for content in (PARTY, other)]
    assert marks[0] == marks[1]
    late(4, other, [other])
    assert other not in newest_first(memory)


def test_a_newer_request_it_was_not_linked_to_still_counts(memory: Memory, late) -> None:
    """It was forgotten already when that request came, so nothing compared
    them. Said again in between, it's compared now."""
    first = "The user asked to forget their search for work."
    memory.about[first] = {JOB}
    memory.say(JOB, first)
    memory.day = 3
    memory.say(FORGET_JOB)  # day 4
    late(3, JOB, [JOB])
    assert memory.recalled()[JOB] is True
    assert JOB not in newest_first(memory)
    late(5, JOB, [JOB])
    assert memory.recalled()[JOB] is False


def test_and_when_nobody_can_tell_it_stays_forgotten(memory: Memory, late, monkeypatch) -> None:
    first = "The user asked to forget their search for work."
    memory.about[first] = {JOB}
    memory.say(JOB, first)
    memory.day = 3
    memory.say(FORGET_JOB)
    before = files(memory)

    def no_model(*_: object) -> list[int]:
        raise RuntimeError("no client model")

    monkeypatch.setattr(same_thing, "judge_same_thing", no_model)
    # The newer request settles it, whatever it's about, so no model is needed.
    assert late(3, JOB, [JOB]) == retain_lifecycle.TOO_LATE
    assert json.loads(files(memory)["canonical.json"]) == json.loads(before["canonical.json"])
    assert memory.recalled()[JOB] is True


def test_all_that_a_repeated_message_brings_back_gets_its_time(memory: Memory, late) -> None:
    """Also what the model left out this time: an older request that comes
    later still must not hide it again."""
    both = "Julie's off to Tom's do. My sister lives in Porto."
    late(1, both, [PARTY, SISTER], is_late=False)
    late(2, FORGET_JULIE, [FORGET_JULIE], is_late=False)
    late(5, BANK, [BANK], is_late=False)
    late(4, both, [SISTER])
    assert memory.recalled()[PARTY] is False
    late(3, "Forget Julie, please", [FORGET_JULIE])
    assert memory.recalled()[PARTY] is False


def test_a_request_repeated_since_is_not_the_message_that_first_made_it(memory: Memory, late) -> None:
    """The first one stated the debt too, so the two were saved together."""
    memory.about[FORGET_DEBT] = {DEBT}
    late(1, "Forget that I'm in debt.", [DEBT, FORGET_DEBT], is_late=False)
    late(3, "Forget that I'm in debt.", [FORGET_DEBT], is_late=False)
    late(2, "I'm in debt.", [DEBT])
    assert memory.recalled()[DEBT] is True
    late(4, "I'm in debt.", [DEBT])
    assert memory.recalled()[DEBT] is False


def test_what_is_brought_back_unchecked_is_shown_to_no_online_ai(memory: Memory, late, monkeypatch) -> None:
    both = "Julie's off to Tom's do. My sister lives in Porto."
    late(1, both, [PARTY, SISTER], is_late=False)
    store = memory.engine._load_canonical_store()
    for record in store.records:
        record.metadata.pop(CHECKED_META_KEY)
    memory.engine._save_canonical_store(store)
    late(2, FORGET_JULIE, [FORGET_JULIE], is_late=False)
    late(5, BANK, [BANK], is_late=False)
    shown: list = []
    monkeypatch.setattr(same_thing, "judge_same_thing", lambda model, new, old: shown.extend([new, *old]) or [])
    monkeypatch.setattr(
        consolidation, "judge_cluster",
        lambda config, records: shown.extend(r.content for r in records) or ConsolidationVerdict(relationship="related"),
    )
    token = CHECKED_ONLY.set(True)
    try:
        late(4, both, [SISTER])
    finally:
        CHECKED_ONLY.reset(token)
    assert PARTY not in shown
    assert memory.recalled()[PARTY] is False


@pytest.mark.parametrize("answers", [True, False])
def test_a_late_longer_name_is_left_to_the_model(memory: Memory, late, monkeypatch, answers: bool) -> None:
    """As for one that arrived in time: "Ann Smith" can be the Ann they asked to
    forget since, and "Ann Arbor" isn't. Unanswered, it's asked again."""
    shown = []

    def same_name(_model: str, new: str, earlier: list[str]) -> list[int]:
        shown.append((new, earlier))
        if not answers:
            raise RuntimeError("no client model")
        return [i for i, content in enumerate(earlier) if content != ARBOR]

    monkeypatch.setattr(same_thing, "judge_same_name", same_name)
    memory.day = 5
    memory.say(FORGET_ANN)
    said = [late(1, "My dentist is Ann Smith", [SMITH]), late(2, "I live in Ann Arbor", [ARBOR])]
    assert shown == [(FORGET_ANN, [SMITH]), (FORGET_ANN, [ARBOR])]
    if answers:
        assert memory.recalled() == {FORGET_ANN: False, SMITH: True, ARBOR: False}
    else:
        assert all(one.startswith("Not judged yet") for one in said)
        assert memory.recalled() == {FORGET_ANN: False}


def test_a_late_longer_name_stays_hidden_when_the_request_was_deleted(memory: Memory, late, monkeypatch) -> None:
    """No model is shown a deleted request, so nobody can say it's another Ann."""
    monkeypatch.setattr(same_thing, "judge_same_name", lambda *_: pytest.fail("shown"))
    memory.day = 5
    memory.say(FORGET_ANN)
    store = memory.engine._load_canonical_store()
    store.records[0] = store.records[0].model_copy(update={"status": "deleted", "deleted_at": 1.0})
    memory.engine._save_canonical_store(store)
    late(1, "My dentist is Ann Smith", [SMITH])
    assert memory.recalled() == {SMITH: True}


@pytest.mark.parametrize("more", [["The user plays the cello."], []])
def test_an_older_message_does_not_rewrite_a_newer_address(memory: Memory, late, more) -> None:
    """Capitals can make it another page. The newer one hasn't been checked yet."""
    upper, lower = (f"The user's project page is https://example.org/{page}." for page in ("Docs", "docs"))
    memory.day = 2
    memory.say(upper)
    before = one(memory, upper)
    late(2, "An older message", [lower, *more])
    assert sorted(memory.recalled()) == sorted([upper, *more])
    after = one(memory, upper)
    assert after["metadata"]["skink/provenance"] == before["metadata"]["skink/provenance"]
    if more:  # forgetting the address leaves this message out, too
        assert after["metadata"][DERIVED_FROM_META_KEY] == {"content": "An older message"}


def test_a_newer_message_still_corrects_an_unchecked_address(memory: Memory, late) -> None:
    upper, lower = (f"The user's project page is https://example.org/{page}." for page in ("Docs", "docs"))
    memory.say(upper)
    late(2, "A newer message", [lower], is_late=False)
    assert list(memory.recalled()) == [lower]
    assert one(memory, lower)["metadata"][CHECKED_META_KEY] is True


OLD_HOME = "The user's address is 5 Elm St."
NEW_HOME = "The user's new address is 123 Main St."
FORGET_HOME = "The user asked to forget their address."


@pytest.mark.parametrize("request_first", [True, False])
@pytest.mark.parametrize("since", [False, True])
def test_asked_again_what_the_message_states_stays(memory: Memory, late, since, request_first) -> None:
    """Both were there already. What the message states isn't what it asks to forget."""
    earlier = "Julie moved to Lyon."
    late(1, "Forget Julie.", [FORGET_JULIE], is_late=False)
    late(2, "News of Julie", [PARTY, earlier], is_late=False)
    if since:
        late(4, "I'm job hunting", [JOB], is_late=False)
    facts = [FORGET_JULIE, PARTY] if request_first else [PARTY, FORGET_JULIE]
    late(3, "Forget Julie. Julie is going to Tom's party.", facts, is_late=since)
    assert memory.recalled() == {PARTY: False, earlier: True, FORGET_JULIE: False} | ({JOB: False} if since else {})
    assert [r["content"] for r in stored(memory)].count(PARTY) == 1
    assert one(memory, PARTY)["metadata"]["skink/provenance"]["at"].startswith("2026-11-03")


@pytest.mark.parametrize("known", ["neither", "request", "address", "both"])
@pytest.mark.parametrize("since", [False, True])
def test_forgetting_an_address_keeps_the_new_one(memory: Memory, late, since, known) -> None:
    memory.about[FORGET_HOME] = {OLD_HOME, NEW_HOME}
    late(1, "Hello", [OLD_HOME], is_late=False)
    if known in ("request", "both"):
        late(2, "Forget my address", [FORGET_HOME], is_late=False)
    if known in ("address", "both"):
        late(3, "I moved", [NEW_HOME], is_late=False)
    if since:
        late(5, "I'm job hunting", [JOB], is_late=False)
    late(4, "Forget my address. My new address is 123 Main St.", [FORGET_HOME, NEW_HOME], is_late=since)
    assert memory.recalled() == {OLD_HOME: True, NEW_HOME: False, FORGET_HOME: False} | ({JOB: False} if since else {})


@pytest.mark.parametrize("since", [False, True])
def test_asked_again_a_forgotten_one_it_states_comes_back(memory: Memory, late, since) -> None:
    late(1, "Julie's news", [PARTY], is_late=False)
    late(2, "Forget Julie.", [FORGET_JULIE], is_late=False)
    if since:
        late(4, "I'm job hunting", [JOB], is_late=False)
    late(3, "Forget Julie. Julie is going to Tom's party.", [PARTY, FORGET_JULIE], is_late=since)
    assert memory.recalled()[PARTY] is False

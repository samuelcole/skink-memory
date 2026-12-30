"""Skink doesn't remember passwords, codes, or card and ID numbers (SKK-577).

The model says what in a message is one; whatever it lists is taken out before
anything is stored. Everything here is made up, and the model is scripted.
"""

from __future__ import annotations

import json
from pathlib import Path

import mcp.types as types
import pytest

from conftest import mcp_client
from test_sampling import _asks_whether_to_keep
from skink_memory.engine import keep, recall_strategies
from skink_memory.engine.design.retain.lifecycle import NOT_JUDGED, NOT_JUDGED_BUT_FORGOT, TOO_LATE
from skink_memory.engine.keep import KeepJudgeConfig, KeepVerdict
from skink_memory.engine.milamem import MilaMemConfig, MilaMemMemorySystem

ASKED = "The user asked to forget "


@pytest.fixture
def told(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Tells Skink a message, with the model's answer, and gives what's
    recalled and everything on disk."""
    engine = MilaMemMemorySystem(
        config=MilaMemConfig(
            name="secrets",
            raw_store_path=str(tmp_path / "raw.json"),
            canonical_store_path=str(tmp_path / "canonical.json"),
            recall_strategy={"kind": "bm25"},
        ),
        storage_dir=tmp_path,
    )
    engine._retain_lifecycle.keep_judge = KeepJudgeConfig(enabled=True, llm_model="scripted")

    def tell(message: str, facts: list[str], secrets: list[str]) -> tuple[list[str], str]:
        verdict = KeepVerdict(keep=True, facts=facts, secrets=secrets)
        monkeypatch.setattr(keep, "_verdict", lambda content, config: verdict)
        engine.retain(
            message,
            metadata={"skink/provenance": {"source": "user_turn", "at": "2026-12-24T00:00:00Z"}},
        )
        store = tmp_path / "canonical.json"
        records = json.loads(store.read_text())["records"] if store.exists() else []
        disk = "\n".join(
            json.dumps(json.loads(path.read_text()), ensure_ascii=False)
            for path in tmp_path.rglob("*.json")
        )
        return [record["content"] for record in records], disk

    return tell


def test_the_rest_of_the_message_is_kept(told) -> None:
    fact = "The user's wifi is called Fernhouse."
    kept, disk = told(
        "The wifi is called Fernhouse and the password is tangerine42.", [fact], ["tangerine42"]
    )
    assert kept == [fact]
    # Not in the message kept beside the memory, or in the raw store, either.
    assert "tangerine" not in disk
    assert "Fernhouse and the password is …." in disk


@pytest.mark.parametrize(
    "written",
    ["The user's Visa is 4539-1488-0343-6467.", "The user has a Visa ending in 6467."],
)
def test_a_fact_the_model_wrote_with_one_is_dropped(told, written: str) -> None:
    kept, disk = told(
        "Pay with my Visa, 4539 1488 0343 6467. I'm in Leith.",
        [written, "The user is in Leith."],
        ["4539 1488 0343 6467"],
    )
    assert kept == ["The user is in Leith."]
    assert "6467" not in disk


def test_a_message_with_nothing_else_is_no_memory(told) -> None:
    kept, disk = told("My bank card PIN: 9031.", [], ["9031"])
    assert kept == []
    assert "9031" not in disk


@pytest.mark.parametrize(
    ("message", "listed", "left"),
    [
        ("My PIN is 90 31, I'm Sam.", "9031", "My PIN is …, I'm Sam."),
        ("My PIN is ９０３１, I'm Sam.", "9031", "My PIN is …, I'm Sam."),
        ("Card 4539-1488-0343-6467, I'm Sam.", "4539 1488 0343 6467", "Card …, I'm Sam."),
        ("The password is Plum!, I'm Sam.", "plum!", "The password is …!, I'm Sam."),
        ("It's café-9, I'm Sam.", "cafe\u0301-9", "It's …, I'm Sam."),
        ("暗証番号はsakura22です。I'm Sam.", "sakura22", "暗証番号は…です。I'm Sam."),
        # A word of its own, not every place its characters are.
        ("I'm Sam at 128 Mill Street, code 12.", "12", "I'm Sam at 128 Mill Street, code …."),
        # The model listed only a part.
        ("The password is tangerine42, I'm Sam.", "tangerine", "The password is …, I'm Sam."),
        # The message doesn't have it: only the facts are left.
        ("My PIN is nine zero three one, I'm Sam.", "9031", "The user is Sam."),
        # Only signs.
        ("The password is !!@@##, I'm Sam.", "!!@@##", "The password is …, I'm Sam."),
    ],
)
def test_it_is_cut_out_however_it_is_written(told, message: str, listed: str, left: str) -> None:
    kept, disk = told(message, ["The user is Sam."], [listed])
    assert kept == ["The user is Sam."]
    assert left in disk and message not in disk


@pytest.mark.parametrize(
    ("message", "listed", "left"),
    [
        ("Card 4539 1488 6467 ok, thanks.", ["4539 1488 6467", "6467"], "Card … ok, thanks."),
        ("Codes 4539 1488 6467 today.", ["4539 1488", "1488 6467"], "Codes … today."),
        ("One is !!@@, and again !!@@.", ["!!@@"], "One is …, and again …."),
        ("It's 9031, then 4417 and that's all.", ["4417", "9031"], "It's …, then … and that's all."),
    ],
)
def test_ones_that_overlap_take_nothing_else(message: str, listed: list[str], left: str) -> None:
    assert KeepVerdict(keep=True, secrets=listed).cleaned(message) == left


@pytest.mark.parametrize(
    ("message", "fact", "secret"),
    [
        ("Rob goes to summer camp. It's Summer2024!", "The user's son goes to summer camp.", "Summer2024!"),
        ("I like blue cars. It's blue-sky-mountain.", "The user likes blue cars.", "blue-sky-mountain"),
        ("I start at Leeds in 2025. It's pass2025.", "The user starts at Leeds in 2025.", "pass2025"),
        ("I live at 128 Oak Road, code 12.", "The user lives at 128 Oak Road.", "12"),
    ],
)
def test_a_fact_with_some_of_the_same_words_is_kept(told, message: str, fact: str, secret: str) -> None:
    assert told(message, [fact], [secret])[0] == [fact]


@pytest.mark.parametrize(
    ("message", "fact", "secrets"),
    [
        ("I like tea.", "The user likes tea.", []),
        ("My PIN is 9031, I like tea.", "The user likes tea.", ["9031"]),
        ("My PIN is 9031.", "The user's PIN is nine zero three one.", ["9031"]),
        ("My PIN is nine zero three one.", "The user's PIN is 9031.", ["nine zero three one"]),
        ("My card is 4539 1488. Flat 1488 is mine.", "The user's card ends in 1488.", ["4539 1488"]),
    ],
)
def test_what_is_left_of_a_message_that_had_one_is_not_checked(
    told, message: str, fact: str, secrets: list[str]
) -> None:
    """It's kept, but no online model may have it."""
    kept, disk = told(message, [fact], secrets)
    assert kept == [fact]
    assert ('"skink/checked": true' in disk) == (not secrets)


def test_a_request_beside_one_is_kept(told) -> None:
    kept, _ = told("Forget Karl. My card is 4539-1488-0343-6467.", [], ["4539 1488 0343 6467"])
    assert kept == [f"{ASKED}Karl."]


def test_two_messages_with_nothing_left_are_not_one_message(told, monkeypatch) -> None:
    """Typing the same message again takes a mark off; another one doesn't."""
    monkeypatch.setattr(
        recall_strategies, "embed_texts", lambda model, texts: [[1.0, 0.0] for _ in texts]
    )
    monkeypatch.setattr(KeepVerdict, "cleaned", lambda self, content: keep.CUT)
    told("Karl has a boat.", ["Karl has a boat."], ["x1"])
    told("Forget Karl.", [f"{ASKED}Karl."], [])
    _, disk = told("I'm forty.", ["The user is forty."], ["x2"])
    assert "skink/forgotten" in disk


@pytest.mark.parametrize("theirs", [[f"{ASKED}their wifi password."], []])
def test_a_request_to_forget_one_does_not_repeat_it(told, theirs: list[str]) -> None:
    kept, disk = told("Forget that my wifi password is plum-4419.", theirs, ["plum-4419"])
    assert kept == (theirs or [f"{ASKED}that their wifi password is …."])
    assert "plum" not in disk


def test_a_message_without_one_is_stored_as_typed(told) -> None:
    message = "My passport expires in June 2028."
    kept, disk = told(message, ["The user's passport expires in June 2028."], [])
    assert kept == ["The user's passport expires in June 2028."]
    assert message in disk


@pytest.fixture
def silent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Tells Skink things while its model doesn't answer."""
    engine = MilaMemMemorySystem(
        config=MilaMemConfig(
            name="silent",
            raw_store_path=str(tmp_path / "raw.json"),
            canonical_store_path=str(tmp_path / "canonical.json"),
            recall_strategy={"kind": "bm25"},
        ),
        storage_dir=tmp_path,
    )
    monkeypatch.setattr(
        recall_strategies, "embed_texts", lambda model, texts: [[1.0, 0.0] for _ in texts]
    )
    provenance = {"source": "observed", "at": "2026-12-23T00:00:00Z"}
    engine.retain("Karl is a dentist.", metadata={"skink/provenance": provenance})
    engine._retain_lifecycle.keep_judge = KeepJudgeConfig(enabled=True, llm_model="scripted")
    monkeypatch.setattr(keep, "completion", lambda **_: (_ for _ in ()).throw(RuntimeError()))

    def tell(message: str) -> tuple[str, str]:
        said = engine.retain(
            message,
            metadata={"skink/provenance": {"source": "user_turn", "at": "2026-12-24T00:00:00Z"}},
        )
        return said, "\n".join(path.read_text() for path in tmp_path.rglob("*.json"))

    return tell


@pytest.mark.parametrize(
    "message", ["My wifi password is sunflower.", "Forget that my PIN is 9031.", "I live in Leith."]
)
def test_without_an_answer_nothing_is_stored(silent, message: str) -> None:
    said, disk = silent(message)
    assert said == NOT_JUDGED
    assert not any(word in disk for word in ("sunflower", "9031", "Leith"))


def test_without_an_answer_someone_is_still_forgotten(silent) -> None:
    said, disk = silent("Forget Karl. My wifi password is sunflower.")
    assert said == NOT_JUDGED_BUT_FORGOT and said.startswith(NOT_JUDGED)
    assert f"{ASKED}Karl." in disk and "skink/forgotten" in disk
    assert "sunflower" not in disk


def _older(tmp_path, content: str) -> None:
    """As an earlier version saved it: nothing says that it was checked."""
    path = tmp_path / "canonical.json"
    store = json.loads(path.read_text())
    for record in store["records"]:
        if record["content"] == content:
            record["metadata"].pop("skink/checked")
            record["metadata"]["skink/derived_from"] = {"content": f"{content} The PIN is 9031."}
    path.write_text(json.dumps(store))


def _asks(facts: dict[str, list[str]], shown: list[str]):
    async def answer(context, params):
        text = "".join(m.content.text for m in params.messages)
        if _asks_whether_to_keep(params.systemPrompt):
            said = next(message for message in facts if message in text)
            reply = {"keep": True, "facts": facts[said], "secrets": [], "reason": "a fact"}
        else:
            shown.append(text)
            reply = {"relationship": "unrelated", "canonical_id": None, "same_thing": [], "reason": "no"}
        return types.CreateMessageResult(
            role="assistant", content=types.TextContent(type="text", text=json.dumps(reply)), model="test"
        )

    return answer


def _said(at: int) -> dict:
    return {"skink/provenance": {"source": "user_turn", "chat_id": "chat-1", "at": f"2026-12-0{at}T10:00:00+00:00", "site": None, "fragment": None}}


async def test_a_memory_saved_before_this_never_reaches_an_online_model(tmp_path) -> None:
    old, new = "The user's bank PIN is 9031.", "The user's bank is Harbour."
    near, again = "The user's bank PIN is new.", "The user's bank PIN is old."
    facts = {content: [content] for content in (old, new, near, again)}
    shown: list[str] = []
    answer = _asks(facts, shown)
    async with mcp_client(backend="milamem", storage=tmp_path, llm="client", sampling_callback=answer) as session:
        for day, content in enumerate((old, new), 1):
            await session.call_tool("retain", {"content": content}, meta=_said(day))
    _older(tmp_path, old)
    shown.clear()

    async with mcp_client(backend="milamem", storage=tmp_path, llm="client", sampling_callback=answer) as session:

        async def recalled(**asked) -> list[str]:
            found = await session.call_tool("recall", {"query": "What's my bank PIN?", **asked})
            return [memory["content"] for memory in found.structuredContent["memories"]]

        # The one on this computer still has it; the next best takes its place.
        assert (await recalled(top_k=1)) == [old]
        assert (await recalled(top_k=1, checked_only=True)) == [new]
        await session.call_tool("retain", {"content": near, "checked_only": True}, meta=_said(3))
        assert shown and not any("9031" in text for text in shown)
        shown.clear()
        await session.call_tool("retain", {"content": again}, meta=_said(4))
        assert any("9031" in text for text in shown)
        shown.clear()
        # Deleting shows the model what it can pick from.
        await session.call_tool("delete", {"query": "my bank PIN", "checked_only": True})
        assert shown and not any("9031" in text for text in shown)
        shown.clear()
        await session.call_tool("delete", {"query": "my bank PIN"})
        assert any("9031" in text for text in shown)
        listed = (await session.call_tool("memory_list", {})).structuredContent["memories"]
        assert {m["content"] for m in listed if "checked" not in m} == {old}
    assert "checked_only" not in "".join(path.read_text() for path in tmp_path.rglob("*.json"))


async def test_typing_it_again_checks_it_and_drops_its_old_message(tmp_path) -> None:
    fact = "The user's bank is Harbour."
    answer = _asks({"say 1": [fact], "again": [fact.upper()]}, [])
    async with mcp_client(backend="milamem", storage=tmp_path, llm="client", sampling_callback=answer) as session:
        await session.call_tool("retain", {"content": "say 1"}, meta=_said(1))
    _older(tmp_path, fact)
    async with mcp_client(backend="milamem", storage=tmp_path, llm="client", sampling_callback=answer) as session:
        await session.call_tool("retain", {"content": "again"}, meta=_said(2))
        found = await session.call_tool("recall", {"query": "my bank", "checked_only": True, "with_source": True})
    assert [(m["content"], m["source"]) for m in found.structuredContent["memories"]] == [(fact.upper(), "again")]


async def test_the_new_words_of_a_memory_are_looked_at(tmp_path) -> None:
    bank, home = "The user's bank is Harbour.", "The user lives in Leeds."
    judged: list[str] = []

    async def answer(context, params):
        text = "".join(m.content.text for m in params.messages)
        if not _asks_whether_to_keep(params.systemPrompt):
            reply = {"relationship": "unrelated", "canonical_id": None, "same_thing": [], "reason": "no"}
        else:
            judged.append(text)
            said = text.removeprefix("Message:\n")
            reply = {"keep": True, "facts": [said], "secrets": ["9031"] if "9031" in said else [], "reason": "a fact"}
        return types.CreateMessageResult(
            role="assistant", content=types.TextContent(type="text", text=json.dumps(reply)), model="test"
        )

    async with mcp_client(backend="milamem", storage=tmp_path, llm="client", sampling_callback=answer) as session:
        for day, content in enumerate((bank, home), 1):
            await session.call_tool("retain", {"content": content}, meta=_said(day))
    _older(tmp_path, home)
    async with mcp_client(backend="milamem", storage=tmp_path, llm="client", sampling_callback=answer) as session:
        listed = (await session.call_tool("memory_list", {})).structuredContent["memories"]
        ids = {memory["content"]: memory["id"] for memory in listed}

        async def reworded(old: str, new: str, **asked) -> bool:
            judged.clear()
            edited = await session.call_tool("memory_edit", {"id": ids[old], "content": new, **asked}, meta=_said(3))
            memory = edited.structuredContent["memory"]
            assert memory["content"] == new, "it's saved as written"
            ids[new] = memory["id"]
            return memory.get("checked", False)

        assert await reworded(bank, "My bank is Quay.", checked_only=True) and len(judged) == 1
        assert not await reworded("My bank is Quay.", "My bank PIN is 9031.", checked_only=True)
        # The old words, which nobody has looked at, may still be in the new ones.
        assert not await reworded(home, "The user lives in York.", checked_only=True)
        assert judged == []
        # The one on this computer may look at anything.
        assert await reworded("The user lives in York.", "The user lives in Hull.") and len(judged) == 1


async def test_only_an_eligible_reason_goes_to_the_selected_model(tmp_path):
    facts = ['I like tea.', 'I live in Hull.', 'I play guitar.', 'I own a bike.']
    answer = _asks({fact: [fact] for fact in facts}, [])
    async with mcp_client(backend='milamem', storage=tmp_path, llm='client', sampling_callback=answer) as session:
        for day, fact in enumerate(facts, 1):
            await session.call_tool('retain', {'content': fact}, meta=_said(day))
    for fact in facts[2:]:
        _older(tmp_path, fact)
    seen = []

    async def check(context, params):
        text = ''.join(m.content.text for m in params.messages)
        seen.append(text)
        reply = {'keep': False, 'facts': [], 'secrets': ['9031'] if '9031' in text else [], 'reason': 'checked'}
        return types.CreateMessageResult(
            role='assistant', content=types.TextContent(type='text', text=json.dumps(reply)), model='test'
        )

    async with mcp_client(backend='milamem', storage=tmp_path, llm='client', sampling_callback=check) as session:
        rows = (await session.call_tool('memory_list', {})).structuredContent['memories']
        ids = {row['content']: row['id'] for row in rows}
        for fact, reason, online, kept in zip(facts, ['Changed tastes', 'PIN 9031', 'Never send', 'Sold it'],
                                              [True, True, True, False], [True, False, False, True], strict=True):
            result = await session.call_tool('memory_forget', {'id': ids[fact], 'reason': reason, 'checked_only': online})
            assert result.structuredContent == {'forgotten': True, 'reason_kept': kept}
    assert seen == ['Message:\nChanged tastes', 'Message:\nPIN 9031', 'Message:\nSold it']
    disk = ''.join(path.read_text() for path in tmp_path.rglob('*.json'))
    assert 'Never send' not in disk and 'PIN 9031' not in disk
    assert 'Changed tastes' in disk and 'Sold it' in disk


async def test_an_edited_memory_is_unchecked_without_an_answer(tmp_path) -> None:
    answer = _asks({"say 1": ["The user's bank is Harbour."]}, [])
    async with mcp_client(backend="milamem", storage=tmp_path, llm="client", sampling_callback=answer) as session:
        await session.call_tool("retain", {"content": "say 1"}, meta=_said(1))
        listed = (await session.call_tool("memory_list", {})).structuredContent["memories"]
        await session.call_tool("memory_edit", {"id": listed[0]["id"], "content": "My PIN is 9031."}, meta=_said(2))
        found = await session.call_tool("recall", {"query": "my PIN", "checked_only": True})
    assert found.structuredContent["memories"] == []


async def test_what_the_service_answers_about_a_late_message(tmp_path) -> None:
    """The app sends `late`, and goes by these answers (SKK-577)."""
    party, since = "Karl runs a bakery.", "Karl is the user's new neighbor."
    forget = f"{ASKED}Karl."
    facts = {"Karl has a bakery": [party], "Karl moved in": [since], "Forget Karl": [forget]}
    shown: list[str] = []
    judge, silent = _asks(facts, shown), False

    async def answer(context, params):
        if silent:
            return types.ErrorData(code=-32603, message="no model")
        if "How are you?" in str(params.messages):
            reply = json.dumps({"keep": False, "facts": [], "secrets": [], "reason": "small talk"})
            return types.CreateMessageResult(role="assistant", content=types.TextContent(type="text", text=reply), model="test")
        return await judge(context, params)

    async with mcp_client(backend="milamem", storage=tmp_path, llm="client", sampling_callback=answer) as session:
        [retain] = [tool for tool in (await session.list_tools()).tools if tool.name == "retain"]
        assert retain.inputSchema["properties"]["late"]["type"] == "boolean"

        async def said(day: int, content: str, **more) -> dict:
            return (await session.call_tool("retain", {"content": content, **more}, meta=_said(day))).structuredContent

        async def listed() -> set[str]:
            found = (await session.call_tool("memory_list", {})).structuredContent["memories"]
            return {memory["content"] for memory in found}

        assert await said(1, "Karl has a bakery") == {"stored": True}
        assert await said(2, "How are you?") == {"stored": True, "kept": False}
        assert await said(4, "Karl moved in") == {"stored": True}
        assert await said(2, "Karl has a bakery", late=True) == {"stored": True}
        shown.clear()
        assert await said(3, "Forget Karl", late=True) == {"stored": True}
        assert since not in "".join(shown), "the model isn't shown what's newer"
        assert await listed() == {since}
        assert await said(2, "Karl has a bakery", late=True) == {"stored": False, "reason": TOO_LATE}
        assert await listed() == {since}
        silent = True
        assert await said(5, "Forget Karl.") == {"stored": False, "reason": NOT_JUDGED_BUT_FORGOT, "forgot": True}
        assert await said(6, "I like rye.") == {"stored": False, "reason": NOT_JUDGED}
        assert await listed() == set()

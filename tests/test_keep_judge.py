"""Only what says something about the user becomes a memory.

A message typed in a chat is judged before it is stored as a recallable
memory: by the client's model when one answers, and by local rules when none
does. A message judged not worth keeping is still written to the raw store,
since nothing is ever erased; it just can't be recalled.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from conftest import mcp_client
from skink_memory.importer import import_to_milamem, read_facts
from test_sampling import Model, _provenance, _reply

FACT = "I'm vegetarian and I live in Leith."
QUESTION = "What do I like to eat?"


def _records(storage: Path) -> dict[str, dict]:
    path = storage / "canonical.json"
    if not path.exists():
        return {}
    return {record["content"]: record for record in json.loads(path.read_text())["records"]}


def _raw(storage: Path) -> list[str]:
    store = json.loads((storage / "raw.json").read_text())
    return [record["content"] for record in store["records"]]


def _keep_requests(model: Model) -> list:
    return [r for r in model.requests if "KeepVerdict" in (r.systemPrompt or "")]


def _judge(keep_texts: set[str]):
    """A model that keeps exactly the messages in `keep_texts`."""

    async def answer(params):
        system = params.systemPrompt or ""
        if "KeepVerdict" not in system:
            return _reply(json.dumps({"relationship": "unrelated"}))
        text = params.messages[-1].content.text
        keep = any(candidate in text for candidate in keep_texts)
        return _reply(json.dumps({"keep": keep, "reason": "scripted"}))

    return answer


async def _retain(session, content: str, source: str = "user_turn"):
    result = await session.call_tool(
        "retain", {"content": content}, meta={"skink/provenance": _provenance(source)}
    )
    assert not result.isError, result
    return result


async def _recall(session, query: str) -> list[str]:
    result = await session.call_tool("recall", {"query": query})
    assert not result.isError, result
    return [memory["content"] for memory in result.structuredContent["memories"]]


async def test_the_model_decides_what_a_typed_message_is_worth_keeping(tmp_path):
    model = Model(_judge({FACT}), judges_keep=True)
    async with mcp_client(
        backend="milamem", storage=tmp_path, llm="client", sampling_callback=model
    ) as session:
        await _retain(session, FACT)
        await _retain(session, QUESTION)
        recalled = await _recall(session, QUESTION)

    asked = _keep_requests(model)
    assert len(asked) == 2
    assert QUESTION in asked[1].messages[-1].content.text
    assert set(_records(tmp_path)) == {FACT}
    assert _raw(tmp_path) == [FACT, QUESTION]
    assert recalled == [FACT]


async def test_a_question_on_the_same_topic_never_displaces_the_fact(tmp_path):
    questions = [
        "What do I like to eat?",
        "what do I eat again?",
        "Do I eat meat?",
        "where do I live?",
    ]
    model = Model(_judge({FACT}), judges_keep=True)
    async with mcp_client(
        backend="milamem", storage=tmp_path, llm="client", sampling_callback=model
    ) as session:
        await _retain(session, FACT)
        for question in questions:
            await _retain(session, question)
        recalled = await _recall(session, "What do I eat?")

    assert recalled == [FACT]


@pytest.mark.parametrize(
    ("text", "kept"),
    [
        ("thanks!", False),
        ("ok", False),
        ("Hi there", False),
        ("what is my name?", False),
        ("how did you know that?", False),
        ("where do I live?", False),
        ("Can you find me a recipe for dinner", False),
        ("I'm vegetarian.", True),
        ("My partner's name is Alex.", True),
        ("Never bring up Jan again.", True),
        ("Can you remember I'm vegetarian?", True),
        ("Call me Sam from now on", True),
        # The rules read English only; what they can't read, they keep.
        ("Я живу в Лейте", True),
        ("私はベジタリアンです", True),
        ("🙂👍", False),
    ],
)
async def test_without_a_model_rules_decide(tmp_path, text, kept):
    async with mcp_client(backend="milamem", storage=tmp_path, llm="none") as session:
        await _retain(session, text)

    assert (text in _records(tmp_path)) == kept
    assert _raw(tmp_path) == [text]


async def test_nothing_is_stored_until_the_model_answers(tmp_path):
    """It could hold a password, and only the model can tell (SKK-577)."""
    answers = False

    async def broken(params):
        if "KeepVerdict" in (params.systemPrompt or ""):
            return _reply('{"keep": true}' if answers else "I think so, yes!")
        return _reply(json.dumps({"relationship": "unrelated"}))

    async with mcp_client(
        backend="milamem", storage=tmp_path, llm="client", sampling_callback=Model(broken, judges_keep=True)
    ) as session:
        first = await _retain(session, FACT)
        assert first.structuredContent["stored"] is False
        assert "Not judged yet" in first.structuredContent["reason"]
        assert _records(tmp_path) == {}
        assert FACT not in "".join(p.read_text() for p in tmp_path.rglob("*.json"))
        answers = True
        assert (await _retain(session, FACT)).structuredContent == {"stored": True}

    assert set(_records(tmp_path)) == {FACT}


@pytest.mark.parametrize("source", ["observed", "inferred"])
async def test_only_what_the_user_typed_is_judged(tmp_path, source):
    model = Model(_judge(set()), judges_keep=True)
    async with mcp_client(
        backend="milamem", storage=tmp_path, llm="client", sampling_callback=model
    ) as session:
        await _retain(session, QUESTION, source=source)

    assert _keep_requests(model) == []
    assert QUESTION in _records(tmp_path)


def test_an_import_is_not_judged(tmp_path):
    facts = tmp_path / "facts.md"
    facts.write_text("Do I still prefer tea?\n")
    storage = tmp_path / "storage"

    import_to_milamem(read_facts(facts), storage, llm="none", embedding="st:all-MiniLM-L6-v2")

    assert "Do I still prefer tea?" in _records(storage)

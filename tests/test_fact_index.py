"""A typed message becomes the facts it states, each pointing back to it.

When the model keeps a message, it also writes down what the message says
about the user, one short fact each. Recall searches those facts; the
message itself stays word for word in the raw store, and the agent can ask
for it with any fact.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from conftest import mcp_client
from skink_memory.omp_exchange import export_bundle
from test_sampling import Model, _provenance, _reply

MESSAGE = "oh can you show me vegetarian recipes, i don't eat meat. we just moved to Leith btw"
VEGETARIAN = "The user is vegetarian."
LEITH = "The user lives in Leith."
PAGE = "The user eats steak every week."


def _canonical(storage: Path) -> list[dict]:
    return json.loads((storage / "canonical.json").read_text())["records"]


def _by_content(storage: Path) -> dict[str, dict]:
    return {record["content"]: record for record in _canonical(storage)}


def _raw(storage: Path) -> list[dict]:
    return json.loads((storage / "raw.json").read_text())["records"]


def _writer(facts_by_message: dict[str, list[str]], *, relationship: str = "unrelated"):
    """A model that keeps each message with the facts given for it, and
    answers every comparison of two memories with `relationship`, picking
    the newer one."""

    async def answer(params):
        system = params.systemPrompt or ""
        if "KeepVerdict" in system:
            text = params.messages[-1].content.text
            for message, facts in facts_by_message.items():
                if message in text:
                    return _reply(json.dumps({"keep": True, "facts": facts, "reason": "scripted"}))
            return _reply(json.dumps({"keep": False, "facts": [], "reason": "scripted"}))
        ids = re.findall(r"id='([^']+)'", "".join(m.content.text for m in params.messages))
        return _reply(
            json.dumps({"relationship": relationship, "canonical_id": ids[0], "reasoning": "scripted"})
        )

    return answer


async def _retain(session, content: str, source: str = "user_turn"):
    result = await session.call_tool(
        "retain", {"content": content}, meta={"skink/provenance": _provenance(source)}
    )
    assert not result.isError, result
    return result


async def _recall(session, query: str, **extra) -> list[dict]:
    result = await session.call_tool("recall", {"query": query, **extra})
    assert not result.isError, result
    return result.structuredContent["memories"]


async def test_a_message_becomes_the_facts_it_states(tmp_path):
    model = Model(_writer({MESSAGE: [VEGETARIAN, LEITH]}), judges_keep=True)
    async with mcp_client(
        backend="milamem", storage=tmp_path, llm="client", sampling_callback=model
    ) as session:
        await _retain(session, MESSAGE)

    records = _by_content(tmp_path)
    assert set(records) == {VEGETARIAN, LEITH}
    raw = _raw(tmp_path)
    assert [record["content"] for record in raw] == [MESSAGE]
    for fact in (VEGETARIAN, LEITH):
        record = records[fact]
        assert record["status"] == "active"
        assert record["raw_source_id"] == raw[0]["id"]
        assert record["metadata"]["skink/provenance"]["source"] == "user_turn"
        assert record["metadata"]["skink/derived_from"] == {"content": MESSAGE}
    assert records[VEGETARIAN]["id"] != records[LEITH]["id"]


async def test_recall_finds_the_fact_and_brings_the_message_only_when_asked(tmp_path):
    model = Model(_writer({MESSAGE: [VEGETARIAN, LEITH]}), judges_keep=True)
    async with mcp_client(
        backend="milamem", storage=tmp_path, llm="client", sampling_callback=model
    ) as session:
        await _retain(session, MESSAGE)
        plain = await _recall(session, "Is the user vegetarian?")
        sourced = await _recall(session, "Is the user vegetarian?", with_source=True)

    assert plain[0]["content"] == VEGETARIAN
    assert all("source" not in memory for memory in plain)
    assert all(MESSAGE not in json.dumps(memory) for memory in plain)
    assert sourced[0]["content"] == VEGETARIAN
    assert sourced[0]["source"] == MESSAGE


async def test_a_memory_kept_as_typed_has_no_separate_source(tmp_path):
    typed = "I'm allergic to peanuts."
    model = Model(_writer({typed: []}), judges_keep=True)
    async with mcp_client(
        backend="milamem", storage=tmp_path, llm="client", sampling_callback=model
    ) as session:
        await _retain(session, typed)
        sourced = await _recall(session, "allergies", with_source=True)

    assert set(_by_content(tmp_path)) == {typed}
    assert "skink/derived_from" not in _by_content(tmp_path)[typed]["metadata"]
    assert sourced[0]["content"] == typed
    assert "source" not in sourced[0]


async def test_without_a_model_the_message_is_kept_as_typed(tmp_path):
    typed = "I'm vegetarian and I live in Leith."
    async with mcp_client(backend="milamem", storage=tmp_path, llm="client") as session:
        await _retain(session, typed)

    assert set(_by_content(tmp_path)) == {typed}


async def test_a_page_never_supersedes_a_fact_the_model_wrote(tmp_path):
    model = Model(
        _writer({MESSAGE: [VEGETARIAN]}, relationship="conflict"), judges_keep=True
    )
    async with mcp_client(
        backend="milamem", storage=tmp_path, llm="client", sampling_callback=model
    ) as session:
        await _retain(session, MESSAGE)
        await _retain(session, PAGE, "observed")

    records = _by_content(tmp_path)
    assert records[VEGETARIAN]["status"] == "active"


async def test_a_newer_message_supersedes_one_fact_and_leaves_the_other(tmp_path):
    later = "actually I eat meat again"
    no_longer = "The user is no longer vegetarian."
    model = Model(
        _writer({MESSAGE: [VEGETARIAN, LEITH], later: [no_longer]}, relationship="conflict"),
        judges_keep=True,
    )
    async with mcp_client(
        backend="milamem", storage=tmp_path, llm="client", sampling_callback=model
    ) as session:
        await _retain(session, MESSAGE)
        await _retain(session, later)

    records = _by_content(tmp_path)
    assert records[no_longer]["status"] == "active"
    assert records[VEGETARIAN]["status"] == "superseded"
    assert records[LEITH]["status"] == "active"
    assert [record["content"] for record in _raw(tmp_path)] == [MESSAGE, later]


async def test_an_export_keeps_the_users_words_with_each_fact(tmp_path):
    model = Model(_writer({MESSAGE: [VEGETARIAN, LEITH]}), judges_keep=True)
    async with mcp_client(
        backend="milamem", storage=tmp_path, llm="client", sampling_callback=model
    ) as session:
        await _retain(session, MESSAGE)

    exported = [m for m in export_bundle(tmp_path)["memories"] if m.get("body") in (VEGETARIAN, LEITH)]
    assert len(exported) == 2
    assert all(MESSAGE in json.dumps(memory) for memory in exported)


async def test_a_fact_the_model_repeats_is_stored_once(tmp_path):
    model = Model(
        _writer({MESSAGE: [VEGETARIAN, " the user is vegetarian. ", LEITH]}), judges_keep=True
    )
    async with mcp_client(
        backend="milamem", storage=tmp_path, llm="client", sampling_callback=model
    ) as session:
        await _retain(session, MESSAGE)

    assert sorted(record["content"] for record in _canonical(tmp_path)) == sorted([LEITH, VEGETARIAN])


@pytest.mark.parametrize(
    ("said", "fact", "correction", "corrected", "question"),
    [
        (
            "I live in Leith.",
            "The user lives in Leith.",
            "Actually I live in Glasgow now.",
            "The user lives in Glasgow.",
            "Where does the user live?",
        ),
        (
            "My partner is called James.",
            "The user's partner is named James.",
            "Sorry, my partner is called Taylor.",
            "The user's partner is named Taylor.",
            "What is the user's partner called?",
        ),
        (
            "I'm vegetarian.",
            "The user is vegetarian.",
            "I don't eat a vegetarian diet any more.",
            "The user no longer eats a vegetarian diet.",
            "Is the user vegetarian?",
        ),
    ],
)
async def test_a_correction_replaces_the_fact_it_corrects(
    tmp_path, said, fact, correction, corrected, question
):
    model = Model(
        _writer({said: [fact], correction: [corrected]}, relationship="conflict"),
        judges_keep=True,
    )
    async with mcp_client(
        backend="milamem", storage=tmp_path, llm="client", sampling_callback=model
    ) as session:
        await _retain(session, said)
        await _retain(session, correction)
        recalled = await _recall(session, question)

    assert [memory["content"] for memory in recalled] == [corrected]
    records = _by_content(tmp_path)
    assert records[fact]["status"] == "superseded"
    assert records[fact]["superseded_by"] == records[corrected]["id"]
    assert [record["content"] for record in _raw(tmp_path)] == [said, correction]


async def test_a_similar_fact_the_model_calls_unrelated_replaces_nothing(tmp_path):
    home, work = "I live in Leith.", "I work in Glasgow."
    lives, works = "The user lives in Leith.", "The user works in Glasgow."
    model = Model(_writer({home: [lives], work: [works]}), judges_keep=True)
    async with mcp_client(
        backend="milamem", storage=tmp_path, llm="client", sampling_callback=model
    ) as session:
        await _retain(session, home)
        await _retain(session, work)

    records = _by_content(tmp_path)
    assert records[lives]["status"] == records[works]["status"] == "active"


@pytest.mark.parametrize("repeated_first", [False, True])
async def test_a_fact_is_never_folded_into_a_memory_the_same_message_replaced(
    tmp_path, repeated_first
):
    """One stored memory holds two facts; one message changes the first and
    repeats the second. The repeated fact must stay in recall."""
    both = "The user lives in Boston and works at Acme."
    austin, acme = "The user lives in Austin.", "The user works at Acme."
    said, later = "I live in Boston and work at Acme.", "I live in Austin now, still at Acme."
    facts = [acme, austin] if repeated_first else [austin, acme]
    writes = _writer({said: [both], later: facts})

    async def answer(params):
        if "KeepVerdict" in (params.systemPrompt or ""):
            return await writes(params)
        text = "".join(m.content.text for m in params.messages)
        ids = re.findall(r"id='([^']+)'", text)
        moved = austin in text
        return _reply(
            json.dumps(
                {
                    "relationship": "conflict" if moved else "duplicate",
                    "canonical_id": ids[0] if moved else ids[1],
                    "reasoning": "scripted",
                }
            )
        )

    model = Model(answer, judges_keep=True)
    async with mcp_client(
        backend="milamem", storage=tmp_path, llm="client", sampling_callback=model
    ) as session:
        await _retain(session, said)
        await _retain(session, later)

    records = _by_content(tmp_path)
    assert records[both]["status"] == "superseded"
    assert records[austin]["status"] == "active"
    assert records[acme]["status"] == "active"


@pytest.mark.parametrize("repeated_first", [False, True])
async def test_a_fact_the_message_repeats_is_not_replaced_by_its_other_facts(
    tmp_path, repeated_first
):
    dog, cat = "The user has a dog named Rex.", "The user has a cat named Rex."
    said, later = "I have a dog named Rex.", "I have a dog and a cat, both named Rex."
    facts = [dog, cat] if repeated_first else [cat, dog]
    model = Model(_writer({said: [dog], later: facts}, relationship="conflict"), judges_keep=True)
    async with mcp_client(
        backend="milamem", storage=tmp_path, llm="client", sampling_callback=model
    ) as session:
        await _retain(session, said)
        await _retain(session, later)

    records = _by_content(tmp_path)
    assert records[dog]["status"] == records[cat]["status"] == "active"


async def test_a_fact_the_user_repeats_after_a_page_becomes_theirs(tmp_path):
    glasgow, said = "The user lives in Glasgow.", "I live in Leith."
    model = Model(_writer({said: [LEITH]}, relationship="conflict"), judges_keep=True)
    async with mcp_client(
        backend="milamem", storage=tmp_path, llm="client", sampling_callback=model
    ) as session:
        await _retain(session, LEITH, "observed")
        await _retain(session, said)
        await _retain(session, glasgow, "observed")

    active = [
        (record["content"], record["metadata"]["skink/provenance"]["source"])
        for record in _canonical(tmp_path)
        if record["status"] == "active"
    ]
    assert (LEITH, "user_turn") in active

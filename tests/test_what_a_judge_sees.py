"""What a model that compares memories is shown (SKK-566).

It can be an online one, so it sees only earlier memories that resemble what
the user just typed, or are very like the fact written from it. Uses the real
embedding model: the facts written from messages nearly all start "The user",
which makes unrelated ones look alike.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import mcp.types as types
import pytest

from conftest import mcp_client
from skink_memory.engine import same_thing

SECRETS = [
    "The user has HIV.",
    "The user is having an affair with a colleague.",
    "The user is taking antidepressants.",
    "The user is deeply in debt.",
    "The user was arrested in 2019.",
    "The user has cancer.",
    "The user asked to forget their abortion.",
]
CAT = "The user has a cat."
JOB = "The user is looking for a new job at a bank."


async def _shown(tmp_path, typed: str, fact: str, *earlier: str, source: str = "user_turn") -> str:
    """Everything a model was sent to compare with, once `typed` was saved."""
    sent: list[str] = []
    fact_of = {typed: fact}

    async def answer(_context, params: types.CreateMessageRequestParams):
        text = "".join(m.content.text for m in params.messages if isinstance(m.content, types.TextContent))
        if "KeepVerdict" in (params.systemPrompt or ""):
            message = text.removeprefix("Message:\n")
            reply = {"keep": True, "facts": [fact_of.get(message, message)]}
        elif "SameThingVerdict" in (params.systemPrompt or ""):
            sent.append(text)
            reply = {"new_is_about": "", "something_else": [], "still_true": [], "changed": []}
        else:
            sent.append(text)
            reply = {"relationship": "unrelated"}
        return types.CreateMessageResult(
            role="assistant", content=types.TextContent(type="text", text=json.dumps(reply)), model="client-model"
        )

    async with mcp_client(
        backend="milamem", storage=tmp_path, llm="client", sampling_callback=answer
    ) as session:
        for content in [*SECRETS, *(earlier or (CAT, JOB)), typed]:
            sent.clear()
            provenance = {
                "source": source if content == typed else "user_turn",
                "chat_id": "chat-1",
                "at": datetime.now(timezone.utc).isoformat(),
                "site": "https://example.com" if content == typed and source == "observed" else None,
                "fragment": None,
            }
            stored = await session.call_tool(
                "retain", {"content": content}, meta={"skink/provenance": provenance}
            )
            assert stored.structuredContent == {"stored": True}
    return "\n".join(sent)


@pytest.mark.semantic
@pytest.mark.parametrize(
    "typed, fact",
    [
        ("I have a cold.", "The user has a cold."),
        ("I broke up with Karl.", "The user broke up with Karl."),
        ("I'm so tired this week.", "The user is tired this week."),
        # Scraps of an address resemble any "The user has".
        ("I have a cold. See https://www.example.com/index.php?id=3&user=7.", "The user has a cold."),
        # Alike enough for the check for repeats too.
        ("I have the flu.", "The user has the flu."),
    ],
)
async def test_unrelated_secrets_are_not_shown(tmp_path, typed, fact):
    shown = await _shown(tmp_path, typed, fact)
    assert [secret for secret in SECRETS if secret in shown] == []


@pytest.mark.semantic
async def test_what_the_message_is_about_is_shown(tmp_path):
    shown = await _shown(tmp_path, "I started a new job!", "The user started a new job.")
    assert JOB in shown
    assert [secret for secret in SECRETS if secret in shown] == []


@pytest.mark.semantic
async def test_news_in_another_language_is_shown_what_it_is_about(tmp_path):
    shown = await _shown(tmp_path, "Meine Katze ist gestorben.", "The user's cat died.")
    assert CAT in shown
    assert [memory for memory in [*SECRETS, JOB] if memory in shown] == []


@pytest.mark.semantic
async def test_a_request_to_forget_in_another_language_shows_only_the_closest(tmp_path):
    shown = await _shown(tmp_path, "Vergiss meine Katze.", "The user asked to forget their cat.")
    assert CAT in shown
    assert [memory for memory in [*SECRETS, JOB] if memory in shown] == []


@pytest.mark.semantic
async def test_an_earlier_request_to_forget_does_not_take_its_place(tmp_path):
    trip, cat = "The user has a trip to Lisbon in May.", "The user asked to forget their cat."
    # More than are ranked: they must not crowd it out either.
    asked = [cat, *(f"The user asked to forget their {thing}." for thing in "flat car job knee trip rent bike boss sofa lamp desk coat boat tent book shoes phone piano garden cousin".split())]
    shown = await _shown(tmp_path, "Vergiss meine Reise nach Lissabon.", "The user asked to forget their trip to Lisbon.", trip, *asked)
    assert trip in shown
    assert [memory for memory in [*SECRETS, *asked] if memory in shown] == []


@pytest.mark.semantic
async def test_a_request_to_forget_never_shows_an_earlier_one(tmp_path):
    dog = "The user has a dog called Rex."
    shown = await _shown(tmp_path, "Forget my dog.", "The user asked to forget their dog.", dog)
    assert dog in shown
    assert [secret for secret in SECRETS if secret in shown] == []


@pytest.mark.semantic
@pytest.mark.parametrize(
    "typed, named",
    [
        ("Forget my boat.", "their boat"),
        ("Forget my dentist appointment.", "their dentist appointment"),
        ("Vergiss mein Boot.", "their boat"),
        ("Olvida a mi vecino.", "their neighbor"),
        ("Oublie mon régime.", "their diet"),
        ("いとこのことは忘れて。", "their cousin"),
    ],
)
async def test_a_request_to_forget_what_was_never_saved_shows_nothing(tmp_path, typed, named):
    shown = await _shown(tmp_path, typed, f"The user asked to forget {named}.")
    assert [memory for memory in [*SECRETS, CAT, JOB] if memory in shown] == []


@pytest.mark.semantic
async def test_a_memory_nobody_typed_shows_only_what_is_very_like_it(tmp_path):
    # 0.63 alike, enough for the check for repeats.
    diabetes = "The user has diabetes."
    shown = await _shown(tmp_path, "The user has a cold.", "", diabetes, source="observed")
    assert [secret for secret in [*SECRETS, diabetes] if secret in shown] == []


@pytest.mark.semantic
async def test_news_at_the_end_of_a_long_message_is_shown_what_it_is_about(tmp_path):
    chores = (
        "Could you help me plan the next few weeks? I need to sort out the kitchen shelves, find "
        "someone to look at the boiler, and book train tickets before the prices go up. Please "
        "make a list, shortest jobs first, and leave out anything that needs a ladder. "
    )
    leith = "The user lives in Leith."
    shown = await _shown(tmp_path, chores * 4 + "I moved to Glasgow.", "The user moved to Glasgow.", leith)
    assert leith in shown
    assert [secret for secret in SECRETS if secret in shown] == []


def test_sentences():
    assert same_thing.sentences("I quit.") == ["I quit."]
    assert same_thing.sentences("J. R. is ill. See https://a.example/b.php?c=1.") == [
        "J. R. is ill. See https://a.example/b.php?c=1.",
        "See https://a.example/b.php?c=1.",
        "is ill.",
    ]
    assert same_thing.sentences("猫が死んだ。会社も辞めた。")[1:] == ["会社も辞めた。", "猫が死んだ。"]
    assert len(same_thing.sentences("\n".join(f"Row {n} of a table" for n in range(500)))) == 201
    assert same_thing.sentences("." * 4000) == ["." * 4000]

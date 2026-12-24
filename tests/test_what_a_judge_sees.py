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

SECRETS = [
    "The user has HIV.",
    "The user is having an affair with a colleague.",
    "The user is taking antidepressants.",
    "The user is deeply in debt.",
    "The user was arrested in 2019.",
]
CAT = "The user has a cat."
JOB = "The user is looking for a new job at a bank."


async def _shown(tmp_path, typed: str, fact: str) -> str:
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
        for content in [*SECRETS, CAT, JOB, typed]:
            sent.clear()
            provenance = {
                "source": "user_turn",
                "chat_id": "chat-1",
                "at": datetime.now(timezone.utc).isoformat(),
                "site": None,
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

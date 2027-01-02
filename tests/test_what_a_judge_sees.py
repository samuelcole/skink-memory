"""What a model that compares memories is shown (SKK-566).

It can be an online one, so it sees only earlier memories that resemble what
the user just typed, or are very like the fact written from it. Uses the real
embedding model: the facts written from messages nearly all start "The user",
which makes unrelated ones look alike.

The tests at the end are about the kind of memory instead: forgotten, unchecked,
replaced and so on. There everything is alike, so only its kind keeps one back.
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import mcp.types as types
import pytest
from mcp.shared.memory import create_connected_server_and_client_session

from conftest import mcp_client
from skink_memory.agent_maps import AgentMapStore
from skink_memory.backends import DEFAULT_EMBEDDING, engine_config
from skink_memory.engine import forgotten, model_calls, recall_strategies, same_thing
from skink_memory.engine.keep import CHECKED_META_KEY
from skink_memory.engine.milamem import MilaMemMemorySystem
from skink_memory.sampling import ClientModel
from skink_memory.server import build_server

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


# One memory of each kind. All have the longer name, for the question about "Karl".
KINDS = {
    "replaced": "The user plays chess with Karl Weber on Sundays.",
    "ordinary": "The user plays chess with Karl Weber on Mondays.",
    "forgotten": "The user plays chess with Karl Weber on Thursdays.",
    "request": "The user asked to forget playing chess with Karl Weber on Thursdays.",
    "unchecked": "The user plays chess with Karl Weber on Wednesdays.",
    "page": "The user plays chess with Karl Weber on Fridays.",
}
# The questions a model can be asked, by the answer each wants.
QUESTIONS = ["KeepVerdict", "ConsolidationVerdict", "SameThingVerdict", "SameNameVerdict", "DeleteDecision"]
ONLINE = pytest.mark.parametrize("online", [False, True], ids=["all memories", "checked only"])


def _only(*shown: str) -> dict[str, bool]:
    """Each kind of memory, and whether it was shown."""
    assert set(shown) <= set(KINDS)
    return {kind: kind in shown for kind in KINDS}


# The AI asked once the store is filled.
ASKED = {"connection": "otari", "model": "asked", "zeroRetention": "yes"}


class _Jobs:
    """A server whose store has one memory of each kind, and all it sends a model."""

    def __init__(self, session, memory: MilaMemMemorySystem, sent: list, nearest: dict[str, str]) -> None:
        self.session, self.memory, self.sent, self.nearest = session, memory, sent, nearest
        self.minute, self.filled = 0, False

    async def retain(self, content: str, *, online: bool = False, source: str = "user_turn") -> None:
        self.minute += 1
        provenance = {
            "source": source,
            "chat_id": "chat-1",
            "at": f"2026-12-01T10:{self.minute:02d}:00Z",
            "site": "https://chess.example" if source == "observed" else None,
            "fragment": None,
        }
        saved = await self.session.call_tool(
            "retain", {"content": content, "checked_only": online},
            meta={"skink/provenance": provenance} | ({"skink/ai": ASKED} if self.filled else {}),
        )
        assert saved.structuredContent == {"stored": True}

    def shown(self) -> dict[str, dict[str, bool]]:
        """Which kinds were in each question asked since the last time."""
        asked: dict[str, dict[str, bool]] = {}
        for question, text in self.sent:
            before = asked.get(question, _only())
            asked[question] = {kind: before[kind] or words in text for kind, words in KINDS.items()}
        self.sent.clear()
        # Every memory in a question is on the list of those its AI saw (SKK-861).
        records = self.memory._load_canonical_store().records
        noted = {r.content for r in records if any(e["ai"] == ASKED for e in self.memory.ai_history.of(r.id))}
        in_any = {kind for kinds in asked.values() for kind, was in kinds.items() if was}
        assert in_any == {kind for kind, words in KINDS.items() if words in noted}
        return asked


@asynccontextmanager
async def _store_of_each_kind(tmp_path, monkeypatch):
    nearest: dict[str, str] = {}  # which kind a text is most like, if any

    def embed(_model: str, texts: list[str]) -> list[list[float]]:
        """All alike enough for every job. After the nearest comes the ordinary one."""
        kind_of = {words: kind for kind, words in KINDS.items()} | nearest
        vectors = []
        for text in texts:
            like = dict.fromkeys(KINDS, 0.0)
            if text not in KINDS.values():
                like["ordinary"] = 0.1
            if text in kind_of:
                like[kind_of[text]] = 0.3
            vectors.append([1.0, *like.values()])
        return vectors

    sent: list[tuple[str, str]] = []

    async def answer(_context, params: types.CreateMessageRequestParams):
        text = "".join(m.content.text for m in params.messages if isinstance(m.content, types.TextContent))
        system = params.systemPrompt or ""
        [question] = [name for name in QUESTIONS if name in system]
        sent.append((question, system + text))
        if question == "KeepVerdict":
            message = text.removeprefix("Message:\n")
            secrets = ["4417"] if "4417" in message else []
            fact = KINDS["unchecked"] if secrets else message
            reply = {"keep": True, "facts": [fact], "secrets": secrets}
        elif question == "ConsolidationVerdict":
            lines = [line for line in text.splitlines() if line.startswith("- id=")]
            reply = {"relationship": "unrelated"}
            if all(any(KINDS[kind] in line for line in lines) for kind in ("replaced", "ordinary")):
                [kept] = [line for line in lines if KINDS["ordinary"] in line]
                reply = {"relationship": "conflict", "canonical_id": kept.split("'")[1]}
        elif question == "SameThingVerdict":
            new, *earlier = text.splitlines()
            about = [
                int(line.split(".")[0])
                for line in earlier
                if KINDS["request"] in new and KINDS["forgotten"] in line
            ]
            reply = {"new_is_about": "", "something_else": [], "still_true": [], "changed": about}
        elif question == "SameNameVerdict":
            reply = {"longer_names": [], "same": []}
        else:
            reply = {"selected_ids": [], "reasoning": "", "ambiguous": False}
        return types.CreateMessageResult(
            role="assistant", content=types.TextContent(type="text", text=json.dumps(reply)), model="client-model"
        )

    monkeypatch.setattr(recall_strategies, "embed_texts", embed)
    memory = MilaMemMemorySystem(
        config=engine_config(llm="client", embedding=DEFAULT_EMBEDDING), storage_dir=tmp_path
    )
    client_model = ClientModel(timeout_s=5)
    monkeypatch.setattr(model_calls, "_client_completer", client_model.complete)
    server = build_server(memory, AgentMapStore(tmp_path), client_model)
    async with create_connected_server_and_client_session(server, sampling_callback=answer) as session:
        jobs = _Jobs(session, memory, sent, nearest)
        for kind, words in KINDS.items():
            # A model finds a code in this one. What's left is kept, unchecked.
            content = f"{words} The door code is 4417." if kind == "unchecked" else words
            await jobs.retain(content, source="observed" if kind == "page" else "user_turn")
        # Each is the kind it's named for, or the tests below show nothing.
        kinds = {words: kind for kind, words in KINDS.items()}
        assert {
            kinds[r.content]: (
                r.status,
                forgotten.is_marked(r),
                forgotten.is_request(r),
                CHECKED_META_KEY in r.metadata,
                r.metadata["skink/provenance"]["source"],
            )
            for r in memory._load_canonical_store().records
        } == {
            "replaced": ("superseded", False, False, True, "user_turn"),
            "ordinary": ("active", False, False, True, "user_turn"),
            "forgotten": ("active", True, False, True, "user_turn"),
            "request": ("active", False, True, True, "user_turn"),
            "unchecked": ("active", False, False, False, "user_turn"),
            "page": ("active", False, False, False, "observed"),
        }
        sent.clear()
        jobs.filled = True
        yield jobs


@ONLINE
@pytest.mark.parametrize("nearest", KINDS)
async def test_kinds_shown_when_a_message_is_saved(tmp_path, monkeypatch, online, nearest):
    """One question compares it with the nearest memory, another asks which it's news about."""
    async with _store_of_each_kind(tmp_path, monkeypatch) as jobs:
        message = "The user beat Karl Weber at chess."
        jobs.nearest[message] = nearest
        await jobs.retain(message, online=online)

        expected = {
            "KeepVerdict": _only(),
            # An earlier request to forget is among them, for any AI.
            "SameThingVerdict": _only("ordinary", "request") if online
            else _only("ordinary", "request", "unchecked", "page"),
        }
        # In place of one that's forgotten, replaced or a request, the next nearest.
        compared = nearest if nearest in ("unchecked", "page") else "ordinary"
        # In place of an unchecked one, nothing: no comparison is made at all.
        if compared == "ordinary" or not online:
            expected["ConsolidationVerdict"] = _only(compared)
        assert jobs.shown() == expected


@ONLINE
async def test_kinds_shown_when_a_message_asks_to_forget(tmp_path, monkeypatch, online):
    """One question asks what it's about, another whether "Karl" is Karl Weber."""
    async with _store_of_each_kind(tmp_path, monkeypatch) as jobs:
        await jobs.retain("The user asked to forget Karl.", online=online)

        shown = _only("ordinary") if online else _only("ordinary", "unchecked", "page")
        assert jobs.shown() == {"KeepVerdict": _only(), "SameThingVerdict": shown, "SameNameVerdict": shown}


@ONLINE
async def test_kinds_shown_when_deleting_by_description(tmp_path, monkeypatch, online):
    async with _store_of_each_kind(tmp_path, monkeypatch) as jobs:
        await jobs.session.call_tool("delete", {"query": "my games with Karl", "checked_only": online}, meta={"skink/ai": ASKED})

        # An earlier request to forget is among them, for any AI.
        shown = _only("ordinary", "request") if online else _only("ordinary", "request", "unchecked", "page")
        assert jobs.shown() == {"DeleteDecision": shown}


async def test_kinds_shown_when_tidying_up(tmp_path, monkeypatch):
    async with _store_of_each_kind(tmp_path, monkeypatch) as jobs:
        await jobs.session.call_tool("consolidate", {}, meta={"skink/ai": ASKED})
        assert jobs.shown() == {"ConsolidationVerdict": _only("ordinary", "unchecked", "page")}


async def test_tidying_up_has_no_checked_only(tmp_path, monkeypatch):
    """It shows unchecked memories, so CONTRACT.md says never to call it with an online AI."""
    async with _store_of_each_kind(tmp_path, monkeypatch) as jobs:
        refused = await jobs.session.call_tool("consolidate", {"checked_only": True})
        assert refused.isError
        assert jobs.shown() == {}

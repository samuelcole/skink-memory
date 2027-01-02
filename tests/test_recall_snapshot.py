"""What a search and the memory list answer today, frozen.

The code between finding a memory and sending it back turns each result into
text and reads it back again. These tests pin what comes out, so that code can
be rewritten and any change in an answer fails here: the order, the scores,
how ties are settled, what happens to two memories with the same words, the
list's totals, and each reply as it goes over the wire.

Some of what's frozen is odd. It's frozen anyway, and each oddity is named
where it's tested, so that changing it is a decision and not an accident.

Most tests use word counts in place of the embedding model: two texts are as
alike as the words they share. That makes ties and scores exact on any
computer, and needs no model. Order is always compared exactly. Scores are
compared to within SCORE_TOLERANCE, and the one test that uses the real model
to within MODEL_SCORE_TOLERANCE, because its arithmetic differs a little
between computers. Everyone here is made up.
"""

from __future__ import annotations

import inspect
import json
import re
import sys
import zlib
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from conftest import mcp_client
from skink_memory.backends import build_memory_system
from skink_memory import omp_exchange as exchange
from skink_memory.engine import forgotten, keep, recall_strategies
from skink_memory.memory_list import MemoryList
from skink_memory.omp_runtime import OmpRuntime, _Store
from skink_memory.server import _handle_recall

EMBEDDING = "st:all-MiniLM-L6-v2"
SCORE_TOLERANCE = 1e-9
MODEL_SCORE_TOLERANCE = 0.005


def _word_counts(model, texts):
    """Stands in for the embedding model: one place for each word a text has."""
    vectors = []
    for text in texts:
        vector = [0.0] * 512
        for word in re.findall(r"[a-z]+", text.lower()):
            vector[zlib.crc32(word.encode()) % 512] = 1.0
        vectors.append(vector)
    return vectors


# The service as it's installed, with the same stand-in.
SERVICE = f"""
import re, sys, zlib
from skink_memory.engine import recall_strategies

{inspect.getsource(_word_counts)}
recall_strategies.embed_texts = _word_counts
from skink_memory.cli import main
main(sys.argv[1:])
"""


@pytest.fixture
def word_counts(monkeypatch):
    monkeypatch.setattr(recall_strategies, "embed_texts", _word_counts)


@asynccontextmanager
async def _service(storage: Path, surface: str = "heams"):
    server = StdioServerParameters(
        command=sys.executable,
        args=["-c", SERVICE, "--storage", str(storage), "--llm", "none", "--surface", surface],
        env={"HF_HUB_OFFLINE": "1"},
    )
    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            yield session


def _memory(storage: Path):
    return build_memory_system("milamem", storage_dir=storage, llm="none", embedding=EMBEDDING)


def _said(minute: int, source: str = "user_turn", chat: str = "chat-1", site: str | None = None) -> dict:
    return {"source": source, "chat_id": chat, "at": f"2026-12-08T10:{minute:02}:00+00:00", "site": site, "fragment": None}


def _retain(memory, content: str, minute: int, **said) -> None:
    memory.retain(content=content, metadata={"skink/provenance": _said(minute, **said)})


def _search(memory, query: str, **arguments) -> list[dict]:
    return _handle_recall(memory, {"query": query, **arguments})["memories"]


def _id(number: int) -> str:
    return f"{number:032x}"


def _same(found: list[dict], expected: list[dict], tolerance: float = SCORE_TOLERANCE) -> None:
    """The same memories in the same order, with nothing more or less on any of
    them, and each score within the tolerance."""

    def scores(memories):
        return [memory.get("score") for memory in memories]

    def rest(memories):
        return [{name: value for name, value in memory.items() if name != "score"} for memory in memories]

    assert rest(found) == rest(expected)
    assert [score is None for score in scores(found)] == [score is None for score in scores(expected)]
    assert [s for s in scores(found) if s is not None] == pytest.approx(
        [s for s in scores(expected) if s is not None], abs=tolerance
    )


def _brief(memories: list[dict]) -> list[tuple]:
    """Each memory's words, score and minute it was said, in order."""
    return [(m["content"], m.get("score"), int(m["provenance"]["at"][14:16])) for m in memories]


def _same_brief(found: list[dict], expected: list[tuple], tolerance: float = SCORE_TOLERANCE) -> None:
    brief = _brief(found)
    assert [(words, minute) for words, _, minute in brief] == [(words, minute) for words, _, minute in expected]
    assert [score for _, score, _ in brief] == pytest.approx([score for _, score, _ in expected], abs=tolerance)


# A store with one memory of each kind a reply treats differently. Saving,
# rewording and visiting go the way the service does them. The request to
# forget and its marks are written straight into the store, as the service
# leaves them, because it takes a model to match a request to a memory.

BEES_MESSAGE = "My sister keeps bees and my brother keeps goats."
BEES = "The user's sister keeps bees."
GOATS = "The user's brother keeps goats."
WASPS = "The user's sister keeps wasps."
ASKED = "The user asked to forget that their sister keeps wasps."
RECEIPT = "The user asked to forget a memory in Settings."
OLD_CAT, CAT = "The user's sister keeps a cat.", "The user's sister keeps two cats."
SHOP, SHOP_SITE = "Bees and hives for sale", "https://hive.example"
NEWS, NEWS_SITE = "Bees in the news", "https://news.example"
FORGOTTEN_AT = "2026-12-08T10:04:00+00:00"
VISITS = ["2026-12-06T09:15:00+00:00", "2026-12-07T18:40:00+00:00"]
BEES_QUERY = "Does the user's sister keep bees?"


@pytest.fixture
def judge(monkeypatch):
    """A scripted model: what it writes down from each message."""
    facts: dict[str, list[str]] = {}

    def completion(**asked):
        message = asked["messages"][-1]["content"].removeprefix("Message:\n")
        said = json.dumps({"keep": True, "facts": facts[message]})
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=said))])

    monkeypatch.setattr(keep, "completion", completion)
    return facts


def _judged(storage: Path):
    memory = _memory(storage)
    memory._retain_lifecycle.keep_judge = keep.KeepJudgeConfig(enabled=True, llm_model="client")
    return memory


def _visit(memory, title: str, site: str, at: str) -> None:
    said = {"source": "observed", "chat_id": "chat-1", "at": at, "site": site, "fragment": None}
    memory.retain(content=title, metadata={"skink/provenance": said, "skink/browsing": True, "skink/visits": [at]})


def _ids(storage: Path) -> dict[str, str]:
    """Each memory's ID by its words. Only for words one memory has."""
    return {record.content: record.id for record in exchange.load_stores(storage)[1].records}


@pytest.fixture
def household(tmp_path, word_counts, judge) -> Path:
    judge.update({
        BEES_MESSAGE: [BEES, GOATS],
        "My sister keeps wasps.": [WASPS],
        "My sister keeps a cat.": [OLD_CAT],
    })
    memory = _judged(tmp_path)
    _retain(memory, BEES_MESSAGE, 1)
    _retain(memory, "My sister keeps wasps.", 2)
    # Forgotten in chat, and then again in Settings.
    store = _Store(tmp_path)
    wasps = _ids(tmp_path)[WASPS]
    forgotten.mark(store.canonical, [wasps], at=exchange._parse_timestamp(FORGOTTEN_AT))
    about = {"skink/news_about": [wasps], "skink/matched_forget": True}
    store.append(_id(1), ASKED, {"skink/provenance": _said(3), **about})
    store.append(_id(2), RECEIPT, {"skink/provenance": _said(4, chat="memory-list"), **about})
    store.save()
    # A page visited on two days, and one visited once.
    for at in VISITS:
        _visit(memory, SHOP, SHOP_SITE, at)
    _visit(memory, NEWS, NEWS_SITE, VISITS[0])
    _retain(memory, "My sister keeps a cat.", 7)
    MemoryList(tmp_path).edit(_ids(tmp_path)[OLD_CAT], CAT, _said(8))
    return tmp_path


def _asked(query: str, storage: Path, **arguments) -> list[dict]:
    return _search(_memory(storage), query, **arguments)


def _sent(result) -> dict:
    """A reply's answer. It goes as text too, and the two say the same."""
    assert result.isError is False
    [text] = result.content
    assert text.type == "text" and json.loads(text.text) == result.structuredContent
    return result.structuredContent


def _observed(site: str) -> dict:
    return {"source": "observed", "chat_id": "chat-1", "at": VISITS[0], "site": site, "fragment": None}


SHOP_FOUND = f"{SHOP} Visited on 2 days. Recent first visits (local): 2026-12-06 09:15, 2026-12-07 18:40."

# Most alike first. The request to forget comes just ahead of what it's about,
# with that memory's score and not its own. The page visited once, the Settings
# request and the cat's old words are never found. A forgotten memory is, and
# is marked; the message it came from no longer comes with it. A page says when
# it was visited, in words added to its own.
HOUSEHOLD_FOUND = [
    {"content": BEES, "provenance": _said(1), "source": BEES_MESSAGE, "checked": True, "score": 0.7715167498104595},
    {"content": ASKED, "provenance": _said(3), "matched_forget": True, "score": 0.6172133998483676},
    {"content": WASPS, "provenance": _said(2), "forgotten": True, "checked": True, "score": 0.6172133998483676},
    {"content": CAT, "provenance": _said(8), "score": 0.5714285714285714},
    {"content": GOATS, "provenance": _said(1), "source": BEES_MESSAGE, "checked": True, "score": 0.4629100498862757},
    {"content": SHOP_FOUND, "provenance": _observed(SHOP_SITE), "score": 0.16903085094570328},
]


async def test_the_reply_to_a_search(household):
    async with _service(household) as session:
        with_source = _sent(await session.call_tool("recall", {"query": BEES_QUERY, "top_k": 10, "with_source": True}))
        plain = _sent(await session.call_tool("recall", {"query": BEES_QUERY, "top_k": 10}))
        first = _sent(await session.call_tool("recall", {"query": BEES_QUERY}))

    assert list(with_source) == ["memories"]
    _same(with_source["memories"], HOUSEHOLD_FOUND)
    # Unless they're asked for, no message comes with any memory.
    assert list(plain) == ["memories"]
    _same(plain["memories"], [{k: v for k, v in memory.items() if k != "source"} for memory in HOUSEHOLD_FOUND])
    # Five at most, unless more are asked for.
    _same(first["memories"], plain["memories"][:5])


async def test_a_search_for_nothing_but_spaces(household):
    """Odd: a query of spaces is accepted. It gives the memories saved last, in
    the order they were saved, with no score on any of them."""
    async with _service(household) as session:
        reply = _sent(await session.call_tool("recall", {"query": " ", "top_k": 3}))

    _same(reply["memories"], [
        {"content": ASKED, "provenance": _said(3), "matched_forget": True},
        {"content": SHOP_FOUND, "provenance": _observed(SHOP_SITE)},
        {"content": CAT, "provenance": _said(8)},
    ])


async def test_the_reply_to_the_list(household):
    async with _service(household) as session:
        everything = _sent(await session.call_tool("memory_list", {}))
        page = _sent(await session.call_tool("memory_list", {"query": "BEES", "limit": 1}))

    ids = _ids(household)
    bees = {"id": ids[BEES], "content": BEES, "provenance": _said(1), "checked": True}
    # Newest first, by when each was said. The bees and the goats were said in
    # one message, and the one saved later comes first. What was forgotten, both
    # requests to forget it and the cat's old words aren't listed or counted.
    assert everything == {
        "memories": [
            {"id": ids[CAT], "content": CAT, "provenance": _said(8)},
            {"id": ids[GOATS], "content": GOATS, "provenance": _said(1), "checked": True},
            bees,
            {"id": ids[NEWS], "content": NEWS, "provenance": _observed(NEWS_SITE), "browsing": True, "visits": VISITS[:1]},
            {"id": ids[SHOP], "content": SHOP, "provenance": _observed(SHOP_SITE), "browsing": True, "visits": VISITS},
        ],
        "total": 5,
        "more": False,
    }
    # The total counts every match, not only the page.
    assert page == {"memories": [bees], "total": 3, "more": True}


def _theirs(record_id: str, body: str) -> dict:
    """A memory's name and first revision in the other protocol."""
    identifier = exchange.omp_identifier(record_id)
    return {"identifier": identifier, "rev": exchange.mint_rev(identifier, [], body), "body": body}


def _author(at: str, who: str = "user") -> dict:
    by = {"id": "user", "kind": "human"} if who == "user" else {"id": "skink:observer", "kind": "system"}
    return {"media_type": "text/plain", "created_at": at, "provenance": [{**by, "contribution": "authored", "at": at}]}


async def test_the_reply_to_the_other_protocols_search(household):
    """The Open Memory Protocol's recall, over the same store: the same memories
    in the same order, in its own shape. A page's visits aren't added to its
    words here, and nothing says a request to forget was matched."""
    async with _service(household, "omp") as session:
        reply = _sent(await session.call_tool("recall", {"query": BEES_QUERY, "limit": 10}))

    ids = _ids(household)
    old_cat = _theirs(ids[OLD_CAT], OLD_CAT)
    replaces = {"target": old_cat["identifier"], "rel": "supersedes", "rev": old_cat["rev"]}
    cat = {"identifier": old_cat["identifier"], "rev": exchange.mint_rev(old_cat["identifier"], [old_cat["rev"]], CAT), "body": CAT}
    assert reply == {
        "results": [
            {"memory": {**_author(_said(1)["at"]), **_theirs(ids[BEES], BEES)}},
            {"memory": {**_author(_said(3)["at"]), **_theirs(ids[ASKED], ASKED)}},
            {"memory": {**_author(_said(2)["at"]), **_theirs(ids[WASPS], WASPS), "skink.forgotten": {"at": FORGOTTEN_AT}}},
            {"memory": {**_author(_said(8)["at"]), "links": [replaces], **cat}},
            {"memory": {**_author(_said(1)["at"]), **_theirs(ids[GOATS], GOATS)}},
            {"memory": {**_author(VISITS[0], "observer"), **_theirs(ids[SHOP], SHOP)}},
        ]
    }


# Order, scores and ties. With word counts, a memory's score is the words it
# shares with the query, over the square root of (its words times the query's).

NEAR, FAR = 2 / 8**0.5, 1 / 8**0.5


@pytest.fixture
def keepers(tmp_path, word_counts) -> Path:
    """Saved in this order. The minute each was said is in another order."""
    memory = _memory(tmp_path)
    for content, minute in (
        ("my brother keeps goats", 1),
        ("my sister keeps goats", 6),
        ("my brother keeps bees", 2),
        ("bees", 5),
        ("my sister keeps bees", 3),
        ("sister bees", 4),
        ("the weather is fine", 7),
    ):
        _retain(memory, content, minute)
    return tmp_path


KEEPERS_FOUND = [
    ("sister bees", 1.0, 4),
    # A tie goes to the memory saved first, whenever each was said.
    ("bees", NEAR, 5),
    ("my sister keeps bees", NEAR, 3),
    ("my sister keeps goats", FAR, 6),
    ("my brother keeps bees", FAR, 2),
    # Odd: a memory with nothing in common is still found, while there's room.
    ("my brother keeps goats", 0.0, 1),
    ("the weather is fine", 0.0, 7),
]


def test_the_most_alike_come_first_and_a_tie_goes_to_the_one_saved_first(keepers):
    found = _asked("sister bees", keepers, top_k=10)
    _same_brief(found, KEEPERS_FOUND)
    # The ties are exact, so nothing but the rule settles them.
    scores = [memory["score"] for memory in found]
    assert scores[1] == scores[2] and scores[3] == scores[4] and scores[5] == scores[6]
    # A limit that falls inside a tie keeps the one saved first.
    _same_brief(_asked("sister bees", keepers, top_k=4), KEEPERS_FOUND[:4])
    _same_brief(_asked("sister bees", keepers, top_k=2), KEEPERS_FOUND[:2])
    _same_brief(_asked("sister bees", keepers), KEEPERS_FOUND[:5])
    # Asking again changes nothing.
    memory = _memory(keepers)
    assert _search(memory, "sister bees", top_k=10) == _search(memory, "sister bees", top_k=10)


@pytest.fixture
def sold(tmp_path, word_counts) -> Path:
    """Bees, and later news about them that shares none of their words. It takes
    a model to link the two, so the link is written straight into the store."""
    store = _Store(tmp_path)
    store.append(_id(1), "my sister keeps bees", {"skink/provenance": _said(1)})
    store.append(_id(2), "my brother keeps goats", {"skink/provenance": _said(2)})
    store.append(_id(3), "she sold them all", {"skink/provenance": _said(3), "skink/news_about": [_id(1)]})
    store.append(_id(4), "my sister keeps a hive", {"skink/provenance": _said(4)})
    store.save()
    return tmp_path


def test_the_newest_news_about_a_match_comes_just_ahead_of_it(sold):
    hive, goats = 3 / 20**0.5, 0.5
    found = [
        # The news has the bees' score. Its own would be 0.
        ("she sold them all", 1.0, 3),
        ("my sister keeps bees", 1.0, 1),
        ("my sister keeps a hive", hive, 4),
        ("my brother keeps goats", goats, 2),
    ]
    _same_brief(_asked("my sister keeps bees", sold, top_k=10), found)
    # The news takes a place: the least alike memory gives its own up.
    _same_brief(_asked("my sister keeps bees", sold, top_k=3), found[:3])
    # Odd: with room for one, the news comes and the match itself doesn't.
    _same_brief(_asked("my sister keeps bees", sold, top_k=1), found[:1])
    # News about a memory that wasn't found doesn't come.
    _same_brief(_asked("brother goats", sold, top_k=1), [("my brother keeps goats", NEAR, 2)])


# Two memories with the same words.


@pytest.fixture
def twins(tmp_path, word_counts) -> Path:
    memory = _memory(tmp_path)
    _retain(memory, "I keep bees.", 1)
    _retain(memory, "I keep bees.", 2, chat="chat-2")
    _retain(memory, "I keep goats.", 3)
    return tmp_path


def _listed_id(storage: Path, minute: int) -> str:
    [found] = [m["id"] for m in MemoryList(storage).list()["memories"] if m["provenance"]["at"] == _said(minute)["at"]]
    return found


def test_two_memories_with_the_same_words_are_both_found(twins):
    bees = 1 / 3**0.5
    first = {"content": "I keep bees.", "provenance": _said(1), "score": bees}
    second = {"content": "I keep bees.", "provenance": _said(2, chat="chat-2"), "score": bees}
    goats = {"content": "I keep goats.", "provenance": _said(3), "score": 0.0}
    # Each once, with what was said about itself, the one saved first ahead.
    _same(_asked("bees", twins, top_k=10), [first, second, goats])
    _same(_asked("bees", twins, top_k=1), [first])

    # Forgetting one marks that one alone.
    assert MemoryList(twins).forget(_listed_id(twins, 2)) == {"forgotten": True}
    _same(_asked("bees", twins, top_k=10), [first, {**second, "forgotten": True}, goats])
    listed = MemoryList(twins).list()
    assert ([m["provenance"] for m in listed["memories"]], listed["total"]) == ([_said(3), _said(1)], 2)


BEES_TYPED, BOTH_TYPED = "I keep bees.", "My sister and I keep bees."
KEEPS_BEES, HAS_SISTER = "The user keeps bees.", "The user has a sister."


def test_a_message_goes_with_no_memory_once_the_same_words_were_forgotten(tmp_path, word_counts, judge):
    judge.update({BEES_TYPED: [KEEPS_BEES], BOTH_TYPED: [KEEPS_BEES, HAS_SISTER]})
    memory = _judged(tmp_path)
    _retain(memory, BEES_TYPED, 1)
    _retain(memory, BEES_TYPED, 2)
    _retain(memory, BOTH_TYPED, 3)

    def bees(minute: int, **more) -> dict:
        return {"content": KEEPS_BEES, "provenance": _said(minute), **more, "checked": True, "score": 0.5}

    sister = {"content": HAS_SISTER, "provenance": _said(3), "source": BOTH_TYPED, "checked": True, "score": 0.0}
    # The same memory three times over, each with the message it came from.
    _same(
        _asked("bees", tmp_path, top_k=10, with_source=True),
        [bees(1, source=BEES_TYPED), bees(2, source=BEES_TYPED), bees(3, source=BOTH_TYPED), sister],
    )

    assert MemoryList(tmp_path).forget(_listed_id(tmp_path, 1)) == {"forgotten": True}
    # Odd: the second memory wasn't forgotten, but its message has the same
    # words as the first one's, so it's left out too. Messages are told apart
    # by their words. The third memory has the forgotten words and keeps its
    # message, which is another one.
    _same(
        _asked("bees", tmp_path, top_k=10, with_source=True),
        [bees(1, forgotten=True), bees(2), bees(3, source=BOTH_TYPED), sister],
    )


def test_the_other_protocol_finds_memories_by_their_words(tmp_path, word_counts):
    runtime = OmpRuntime(tmp_path, _memory(tmp_path))
    first = runtime.remember("I keep bees.", provenance=_said(1))
    second = runtime.remember("I keep bees.", provenance=_said(2))
    goats = runtime.remember("I keep goats.", provenance=_said(3))
    # A page with the same words, visited once: a search never finds those.
    _visit(runtime.memory, "I keep bees.", "https://bees.example", VISITS[0])
    [visit] = [record.id for record in exchange.load_stores(tmp_path)[1].records if "skink/visits" in record.metadata]
    page = exchange.omp_identifier(visit)

    def found(**asked) -> list[tuple[str, str]]:
        results = runtime.recall({"query": "bees", **asked})["results"]
        assert all(list(result) == ["memory"] for result in results)
        return [(result["memory"]["identifier"], result["memory"]["body"]) for result in results]

    def name(remembered: dict) -> tuple[str, str]:
        return remembered["identifier"], "I keep bees." if remembered is not goats else "I keep goats."

    assert [m["content"] for m in _asked("bees", tmp_path, top_k=10)] == ["I keep bees.", "I keep bees.", "I keep goats."]
    # Odd: the page comes too, because it has the words of a memory that was
    # found. Each memory comes once, all with those words together, in the
    # order they were saved.
    assert found(limit=10) == [name(first), name(second), (page, "I keep bees."), name(goats)]
    assert found(limit=2) == [name(first), name(second)]
    assert found() == found(limit=10)


# The list's totals.


def test_the_lists_total_counts_every_current_memory_that_matches(tmp_path, word_counts):
    memory, listed = _memory(tmp_path), MemoryList(tmp_path)
    for content, minute in (
        ("I keep bees.", 1), ("I keep bees.", 2), ("I keep goats.", 3), ("My sister keeps bees.", 3),
        ("I keep hens.", 4), ("I keep wasps.", 5), ("I keep hornets.", 6),
    ):
        _retain(memory, content, minute)
    assert listed.list()["total"] == 7
    ids = {(m["content"], m["provenance"]["at"]): m["id"] for m in listed.list()["memories"]}
    second_bees, goats = ids["I keep bees.", _said(2)["at"]], ids["I keep goats.", _said(3)["at"]]
    hens, wasps, hornets = (_listed_id(tmp_path, minute) for minute in (4, 5, 6))
    listed.edit(hens, "I keep ducks.", _said(9))
    assert listed.forget(wasps) == {"forgotten": True}
    sealed = OmpRuntime(tmp_path, memory).forget({"identifier": exchange.omp_identifier(hornets), "reason": "user_request"})
    assert sealed == {"receipt": {"outcome": "forgotten"}}

    def shown(**asked) -> tuple[list[tuple[str, int]], int, bool]:
        found = listed.list(**asked)
        assert list(found) == ["memories", "total", "more"]
        return [(m["content"], int(m["provenance"]["at"][14:16])) for m in found["memories"]], found["total"], found["more"]

    # Newest first. Said in the same minute, the one saved later comes first.
    # Both memories with the same words are listed and counted.
    everything = [("I keep ducks.", 9), ("My sister keeps bees.", 3), ("I keep goats.", 3), ("I keep bees.", 2), ("I keep bees.", 1)]
    assert shown() == (everything, 5, False)
    # The total is of every match: not of this page, nor of what's left after it.
    assert shown(limit=2) == (everything[:2], 5, True)
    assert shown(limit=5) == (everything, 5, False)
    assert shown(after=goats) == (everything[3:], 5, False)
    assert shown(after=goats, limit=1) == (everything[3:4], 5, True)
    # A page can start after a memory that has gone since: it keeps its place.
    assert shown(after=wasps) == (everything[1:], 5, False)
    assert shown(after=hens) == (everything[1:], 5, False)
    bees = [everything[1], *everything[3:]]
    assert shown(query=" BEES ") == (bees, 3, False)
    assert shown(query="bees", limit=1) == (bees[:1], 3, True)
    assert shown(query="bees", after=second_bees) == (bees[2:], 3, False)
    # Words that are current in no memory match nothing.
    for gone in ("hens", "wasps", "hornets"):
        assert shown(query=gone) == ([], 0, False)


# The real embedding model. These scores were measured on an Apple silicon Mac.
# The service runs the model at reduced precision; at full precision each score
# here moves by less than 0.001. MODEL_SCORE_TOLERANCE leaves room for another
# computer's arithmetic, and is far smaller than any gap between neighbours.

MODEL_FOUND = [
    ("I'm allergic to penicillin.", 0.7143821976992287, 0),
    ("My sister keeps bees.", 0.13076432463322848, 2),
    ("I support Hibs.", 0.016941842012298355, 1),
    ("I take the train to work.", -0.05603581963964528, 3),
]


@pytest.mark.semantic
async def test_the_real_models_order_and_scores(tmp_path):
    facts = ["I'm allergic to penicillin.", "I support Hibs.", "My sister keeps bees.", "I take the train to work."]
    async with mcp_client(backend="milamem", storage=tmp_path, llm="none") as session:
        for minute, fact in enumerate(facts):
            stored = await session.call_tool("retain", {"content": fact}, meta={"skink/provenance": _said(minute)})
            assert stored.structuredContent == {"stored": True}
        reply = _sent(await session.call_tool("recall", {"query": "Is the user allergic to any antibiotics?", "top_k": 10}))
    # Odd: a score can be below zero.
    _same_brief(reply["memories"], MODEL_FOUND, MODEL_SCORE_TOLERANCE)

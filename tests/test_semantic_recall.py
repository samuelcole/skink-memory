"""Proves MilaMem recall links a query to a memory with no shared keywords,
using only the local embedding model (never BM25 keyword overlap).
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from conftest import mcp_client

CABIN_FACT = (
    "I've been dreaming of ditching the noise of downtown and settling into "
    "a quiet lakeside cabin, totally off the grid."
)
# The first distractor shares no meaning with the query but shares its exact
# words ("book", "tonight"), so keyword (BM25) recall picks it over the
# meaning-related cabin fact; a model-free "recall" that can't tell the two
# apart is the behavior this test rules out.
DISTRACTORS = [
    "I'm reading a great book about office politics for a work book club "
    "meeting tonight.",
    "My favorite pizza topping is pineapple.",
    "The gym closes early on Sundays, so I need to work out tonight before 6.",
    "I booked a flight for my trip to Chicago next month.",
]
READING_QUERY = "a book about solitude in nature I might enjoy tonight"


def _provenance(chat_id: str) -> dict:
    return {
        "source": "user_turn",
        "chat_id": chat_id,
        "at": datetime.now(timezone.utc).isoformat(),
        "site": None,
        "fragment": None,
    }


@pytest.mark.semantic
async def test_recall_links_query_to_memory_with_no_shared_keywords(tmp_path):
    async with mcp_client(backend="milamem", storage=tmp_path) as session:
        for index, fact in enumerate([CABIN_FACT, *DISTRACTORS]):
            stored = await session.call_tool(
                "retain", {"content": fact}, meta={"skink/provenance": _provenance(f"chat-{index}")}
            )
            assert stored.structuredContent == {"stored": True}

        recalled = await session.call_tool("recall", {"query": READING_QUERY, "top_k": 1})
        memories = recalled.structuredContent["memories"]
        assert len(memories) == 1
        assert memories[0]["content"] == CABIN_FACT

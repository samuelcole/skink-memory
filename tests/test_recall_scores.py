"""Recall says how relevant each memory is.

The app keeps a memory out of a turn when it scores under a floor, so the
server returns each memory's similarity to the query, most relevant first.
"""

from __future__ import annotations

from conftest import mcp_client
from test_sampling import _provenance


async def _retain(session, content: str):
    result = await session.call_tool(
        "retain", {"content": content}, meta={"skink/provenance": _provenance()}
    )
    assert not result.isError, result


async def test_recall_returns_each_memorys_score_most_relevant_first(tmp_path):
    async with mcp_client(backend="milamem", storage=tmp_path, llm="none") as session:
        await _retain(session, "I'm allergic to penicillin.")
        await _retain(session, "I support Hibs.")
        result = await session.call_tool(
            "recall", {"query": "Is the user allergic to any antibiotics?"}
        )

    memories = result.structuredContent["memories"]
    assert [memory["content"] for memory in memories][0] == "I'm allergic to penicillin."
    scores = [memory["score"] for memory in memories]
    assert all(isinstance(score, float) and -1.0 <= score <= 1.0 for score in scores)
    assert scores == sorted(scores, reverse=True)
    assert scores[0] - scores[-1] > 0.1

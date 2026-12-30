"""What survives a repeat visit, Forget and clearing browser history."""

import pytest

from conftest import mcp_client
from skink_memory import omp_exchange as exchange
from skink_memory.memory_list import MemoryList
from skink_memory.omp_runtime import OmpRuntime
from skink_memory.omp_exchange import load_stores


async def _visit(session, host, text, source="observed", *, browsing=None):
    provenance = {
        "source": source, "chat_id": "task", "at": "2026-12-01T10:00:00Z",
        "site": f"https://{host}" if host else None, "fragment": None,
    }
    meta = {"skink/provenance": provenance}
    if browsing is True or (browsing is None and source == "observed"):
        meta["skink/browsing"] = True
    reply = await session.call_tool("retain", {"content": text}, meta=meta)
    assert reply.structuredContent == {"stored": True}


async def _rows(session):
    reply = await session.call_tool("memory_list", {})
    return {row["content"]: row["id"] for row in reply.structuredContent["memories"]}


async def test_daily_stays(tmp_path):
    async with mcp_client(backend="milamem", storage=tmp_path) as session:
        async def stay(at):
            meta = {"skink/browsing": True, "skink/stay": True, "skink/provenance": {
                "source": "observed", "chat_id": "task", "at": at,
                "site": "https://news.example", "fragment": None,
            }}
            reply = await session.call_tool("retain", {"content": "Visited news.example."}, meta=meta)
            assert reply.structuredContent == {"stored": True}

        async def recall():
            reply = await session.call_tool("recall", {"query": "news.example", "checked_only": True},
                                            meta={"skink/browsing": True})
            return reply.structuredContent["memories"]

        await stay("2026-12-01T23:00:00-05:00")
        key = (await _rows(session))["Visited news.example."]
        assert not await recall()
        for day in range(2, 32):
            await stay(f"2026-12-{day:02}T01:15:00-05:00")
        await stay("2026-12-31T20:00:00-05:00")
        [row] = (await session.call_tool("memory_list", {})).structuredContent["memories"]
        assert row["id"] == key and row["browsing"] and not row.get("checked")
        assert len(row["visits"]) == 30 and row["visits"][0] == "2026-12-02T01:15:00-05:00"
        assert row["visits"][-1] == "2026-12-31T01:15:00-05:00"
        assert len(load_stores(tmp_path)[0].records) == 1
        [hit] = await recall()
        assert "30 days" in hit["content"] and "01:15" in hit["content"]
        await session.call_tool("memory_forget", {"id": key})
        await stay("2027-01-01T10:00:00Z")
        assert not await _rows(session)
        assert (await session.call_tool("memory_restore", {"id": key})).structuredContent["memory"]["visits"] == row["visits"]
        await session.call_tool("memory_clear_browsing", {})
        assert not await _rows(session)
        # The generic Settings Forget receipt is not a visit.
        for name in ("raw.json", "canonical.json", "canonical.embeddings.json"):
            stored = (tmp_path / name).read_text()
            assert "news.example" not in stored and "01:15:00-05:00" not in stored


async def test_front_title_belongs_to_the_same_stay(tmp_path):
    async with mcp_client(backend="milamem", storage=tmp_path) as session:
        async def stay(host, day, title=None):
            meta = {"skink/browsing": True, "skink/stay": True, "skink/provenance": {
                "source": "observed", "chat_id": "task", "at": f"2026-12-{day:02}T11:00:00Z",
                "site": "https://" + host, "fragment": None,
            }}
            if title is not None:
                meta["skink/frontTitle"] = title
            return await session.call_tool("retain", {"content": f"Visited {host}."}, meta=meta)

        for title in ("", "two\nlines", "x" * 121, True):
            assert (await stay("arc.example", 1, title)).isError
        await stay("arc.example", 1)
        key = (await _rows(session))["Visited arc.example."]
        title = "Arc | Breaking News and World Events"
        await stay("arc.example", 1, title)
        await stay("arc.example", 1, "A different headline")
        await stay("arc.example", 2)
        assert await _rows(session) == {f"Visited arc.example. {title}": key}
        await session.call_tool("recall", {"query": "world events"})
        cache = tmp_path / "canonical.embeddings.json"
        assert title in cache.read_text()
        await stay("arc.example", 3, "Arc Daily")
        assert await _rows(session) == {"Visited arc.example. Arc Daily": key}
        assert title not in cache.read_text() and title not in (tmp_path / "canonical.json").read_text()
        assert title not in (tmp_path / "raw.json").read_text()
        await stay("hill.example", 1, "Hill | Mountain walks")
        assert "Visited hill.example. Hill | Mountain walks" in await _rows(session)
        await session.call_tool("memory_forget", {"id": key})
        await stay("arc.example", 4, "A third title")
        assert len(await _rows(session)) == 1
        await session.call_tool("memory_clear_browsing", {"host": "arc.example"})
        assert "Arc Daily" not in (tmp_path / "canonical.json").read_text()
        assert len(await _rows(session)) == 1


async def test_repeat_and_clear(tmp_path):
    calls = []

    async def unexpected(*args):
        calls.append(True)
        raise AssertionError("browsing must not ask the model")

    async with mcp_client(backend="milamem", storage=tmp_path, llm="client", sampling_callback=unexpected) as session:
        for _ in range(20):
            await _visit(session, "arc.example", "Opened Salt wheel on arc.example.")
        await _visit(session, "arc.example", "Opened Salt wheels on arc.example.")
        assert not calls
        rows = await _rows(session)
        assert len(rows) == 2
        assert len(load_stores(tmp_path)[0].records) == 2
        key = rows["Opened Salt wheel on arc.example."]
        await session.call_tool("memory_forget", {"id": key})
        await _visit(session, "arc.example", "Opened Salt wheel on arc.example.")
        assert len(await _rows(session)) == 1

    async with mcp_client(backend="milamem", storage=tmp_path) as session:
        await _visit(session, "sub.arc.example", "A separate guess.", "inferred")
        await _visit(session, "notarc.example", "A separate site.")
        await _visit(session, None, "My favorite shop is arc.example.", "user_turn")
        await session.call_tool("recall", {"query": "Salt wheels"})
        cache = tmp_path / "canonical.embeddings.json"
        assert "Salt wheels" in cache.read_text()
        assert (await session.call_tool("memory_clear_browsing", {"host": ""})).isError
        assert (await session.call_tool("memory_clear_browsing", {"under": True})).isError
        assert len(await _rows(session)) == 4
        assert not (await session.call_tool("memory_clear_browsing", {"host": "arc.example"})).isError
        assert len(await _rows(session)) == 3
        await session.call_tool("recall", {"query": "favorite shop"})
        assert "Salt wheel" not in cache.read_text()
        assert (await session.call_tool("memory_restore", {"id": key})).structuredContent == {"memory": None}
        for name in ("raw.json", "canonical.json", "canonical.embeddings.json"):
            (tmp_path / f".{name}.1b2c3d4e.tmp").write_text("A separate guess.")
        other = tmp_path / ".other.json.1b2c3d4e.tmp"
        other.write_text("not Skink's")
        for _ in range(2):
            assert not (await session.call_tool("memory_clear_browsing", {"host": "arc.example", "under": True})).isError
        assert list(tmp_path.glob(".*.tmp")) == [other]
        assert set(await _rows(session)) == {"A separate site.", "My favorite shop is arc.example."}

    async with mcp_client(backend="milamem", storage=tmp_path) as session:
        assert not (await session.call_tool("memory_clear_browsing", {})).isError
        assert list(await _rows(session)) == ["My favorite shop is arc.example."]
    for path in tmp_path.rglob("*"):
        if path.is_file():
            content = path.read_bytes()
            assert b"Salt wheel" not in content and b"separate" not in content, path
    canonical = load_stores(tmp_path)[1]
    assert set(canonical.pending_consolidation_ids) <= {r.id for r in canonical.records}


async def test_only_new_app_observations_are_eligible_for_online_recall(tmp_path):
    async with mcp_client(backend="milamem", storage=tmp_path) as session:
        await _visit(session, "reef.example", "Old coral observation.", browsing=False)
        await _visit(session, "reef.example", "New coral observation.")
        await _visit(session, "reef.example", "A coral guess.", "inferred", browsing=True)

        async def recalled(enabled):
            reply = await session.call_tool(
                "recall", {"query": "coral", "top_k": 10, "checked_only": True},
                meta={"skink/browsing": enabled},
            )
            return reply.structuredContent["memories"]

        assert await recalled(False) == []
        [visit] = await recalled(True)
        assert visit["content"] == "New coral observation." and "checked" not in visit
        assert await recalled(False) == []
        bundle = exchange.export_bundle(tmp_path)
        assert not (await session.call_tool("memory_clear_browsing", {})).isError
        assert await recalled(True) == []

    other = tmp_path / "import"
    exchange.import_bundle(bundle, other)
    async with mcp_client(backend="milamem", storage=other) as session:
        assert len(await _rows(session)) == 3
        assert await recalled(True) == []
        cleared = await session.call_tool("memory_clear_browsing", {})
        assert not cleared.isError and not await _rows(session)
        assert not any(b"coral observation" in f.read_bytes() for f in other.rglob("*") if f.is_file())


async def test_retry_after_only_raw_was_erased_preserves_seal(tmp_path, monkeypatch):
    async with mcp_client(backend="milamem", storage=tmp_path) as session:
        await _visit(session, "reef.example", "Opened Pearl on reef.example.")
    [item] = exchange.export_bundle(tmp_path)["memories"]
    request = {"identifier": item["identifier"], "reason": "user_request"}
    assert OmpRuntime(tmp_path, None).forget(request)["receipt"]["outcome"] == "forgotten"
    before = exchange.export_bundle(tmp_path)["tombstones"]
    assert before
    listed = MemoryList(tmp_path)

    def fail(*args):
        raise OSError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(exchange, "save_canonical_store", fail)
        with pytest.raises(OSError):
            listed.clear_browsing(None, False, lambda: None)
    assert not load_stores(tmp_path)[0].records
    assert listed.clear_browsing(None, False, lambda: None) == {"removed": 1}
    assert "Pearl" not in (tmp_path / "canonical.json").read_text()
    assert exchange.export_bundle(tmp_path)["tombstones"] == before

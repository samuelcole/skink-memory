"""Each memory's list of the AIs that made it and saw it (SKK-861).

Driven through the service's own tools, with a scripted AI. Everyone is made up.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import stat
import subprocess
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import mcp.types as types
import pytest
from mcp.shared.memory import create_connected_server_and_client_session

from skink_memory.agent_maps import AgentMapStore
from skink_memory.backends import DEFAULT_EMBEDDING, engine_config
from skink_memory.engine import ai_history, model_calls, recall_strategies
from skink_memory.engine.milamem import MilaMemMemorySystem
from skink_memory.omp_exchange import export_bundle, import_bundle
from skink_memory.sampling import ClientModel
from skink_memory.server import build_server

MAC = {"connection": "local", "model": "gemma", "zeroRetention": "yes"}
CLOUD = {"connection": "otari", "model": "big", "servingProvider": "acme", "zeroRetention": "yes"}
OTHER = {"connection": "otari", "model": "big", "servingProvider": "other", "zeroRetention": "unknown"}
CAT, DOG = "The user has a cat.", "The user has a dog."


class Store:
    def __init__(self, folder: Path) -> None:
        self.folder, self.minute = folder, 0
        self.relationship = "unrelated"
        self.served: dict | None = None
        self.hold: asyncio.Event | None = None  # the AI waits for it
        self.asked = asyncio.Event()
        self.on_question = lambda: None

    async def answer(self, _context, params: types.CreateMessageRequestParams):
        text = "".join(m.content.text for m in params.messages)
        system = params.systemPrompt or ""
        self.asked.set()
        self.on_question()
        if self.hold is not None:
            await self.hold.wait()
        if "KeepVerdict" in system:
            reply = {"keep": True, "facts": [text.removeprefix("Message:\n")]}
        elif "SameThingVerdict" in system:
            reply = {"new_is_about": "", "something_else": [], "still_true": [], "changed": []}
        elif "ConsolidationVerdict" in system:
            reply = {"relationship": self.relationship}
            if self.relationship != "unrelated":
                newest = [line for line in text.splitlines() if line.startswith("- id=")][0]
                reply["canonical_id"] = newest.split("'")[1]
        else:
            reply = {"selected_ids": [], "reasoning": "", "ambiguous": False}
        meta = {"skink/ai": self.served} if self.served else None
        return types.CreateMessageResult(
            role="assistant", content=types.TextContent(type="text", text=json.dumps(reply)), model="m", _meta=meta
        )

    @asynccontextmanager
    async def open(self):
        memory = MilaMemMemorySystem(
            config=engine_config(llm="client", embedding=DEFAULT_EMBEDDING), storage_dir=self.folder
        )
        client_model = ClientModel(timeout_s=20)
        before = model_calls._client_completer
        model_calls.set_client_completer(client_model.complete)
        try:
            server = build_server(memory, AgentMapStore(self.folder), client_model)
            async with create_connected_server_and_client_session(server, sampling_callback=self.answer) as session:
                self.session = session
                yield self
        finally:
            model_calls.set_client_completer(before)

    async def call(self, tool: str, arguments: dict, ai: dict | None = None, **meta):
        result = await self.session.call_tool(tool, arguments, meta=meta | ({"skink/ai": ai} if ai else {}))
        assert not result.isError, result
        return result.structuredContent

    async def say(self, words: str, ai: dict | None = None, source="user_turn", site=None):
        self.minute += 1
        provenance = {
            "source": source, "chat_id": "c", "at": f"2026-12-01T10:{self.minute:02d}:00Z", "site": site, "fragment": None,
        }
        return await self.call("retain", {"content": words}, ai, **{"skink/provenance": provenance})

    def records(self) -> list[dict]:
        path = self.folder / "canonical.json"
        return json.loads(path.read_text())["records"] if path.exists() else []

    def id_of(self, words: str, status: str = "active") -> str:
        [found] = [r["id"] for r in self.records() if r["content"] == words and r["status"] == status]
        return found

    def lines(self) -> list[dict]:
        path = self.folder / "ai-history.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def history(self, memory_id: str) -> list[tuple]:
        return [(e["kind"], e["ai"]) for e in ai_history.AIHistory(self.folder).of(memory_id)]


@pytest.fixture
def store(tmp_path, monkeypatch) -> Store:
    monkeypatch.setattr(recall_strategies, "embed_texts", lambda model, texts: [[1.0, 0.0] for _ in texts])
    return Store(tmp_path)


async def test_who_made_it_comes_first_then_who_saw_it_once_each(store):
    async with store.open():
        await store.say(CAT, MAC)
        cat = store.id_of(CAT)
        assert store.history(cat) == [("made", MAC)]
        for _ in range(3):
            assert await store.call("memory_seen", {"ids": [cat]}, CLOUD) == {"noted": True}
            await store.call("memory_seen", {"ids": [cat], "kind": "chat"}, CLOUD)  # had it already
        await store.call("memory_seen", {"ids": [cat], "kind": "chat"}, OTHER)
        await store.call("memory_seen", {"ids": [cat]}, MAC)  # made it
    assert store.history(cat) == [("made", MAC), ("seen", CLOUD), ("chat", OTHER)]
    assert len(store.lines()) == 3
    if os.name != "nt":
        assert stat.S_IMODE((store.folder / "ai-history.jsonl").stat().st_mode) == 0o600


async def test_a_memory_compared_with_a_new_one_was_seen(store):
    async with store.open():
        await store.say(CAT, MAC)
        await store.say(DOG, CLOUD)
        await store.call("delete", {"query": "my pets"}, OTHER)
    assert store.history(store.id_of(CAT)) == [("made", MAC), ("seen", CLOUD), ("seen", OTHER)]
    assert store.history(store.id_of(DOG)) == [("made", CLOUD), ("seen", OTHER)]


async def test_nobody_is_named_when_the_app_names_no_ai(store):
    async with store.open():
        await store.say(CAT)
        await store.say(DOG, {"connection": "x"})  # not all there
        cat = store.id_of(CAT)
        await store.call("memory_seen", {"ids": [cat]}, CLOUD)
    assert store.history(cat)[-1] == ("seen", CLOUD)
    assert all(ai is None for _, ai in store.history(cat)[:-1])


async def test_recall_gives_ids_only_when_asked_and_notes_nothing(store):
    async with store.open():
        await store.say(CAT, MAC)
        plain = await store.call("recall", {"query": "pets"}, CLOUD)
        named = await store.call("recall", {"query": "pets", "with_ids": True}, CLOUD)
    assert "id" not in plain["memories"][0]
    assert [m["id"] for m in named["memories"]] == [store.id_of(CAT)]
    assert store.history(store.id_of(CAT)) == [("made", MAC)]


async def test_another_provider_answered(store):
    store.served = OTHER
    async with store.open():
        await store.say(CAT, CLOUD)
    assert sorted(store.history(store.id_of(CAT)), key=str) == sorted([("made", OTHER), ("seen", CLOUD)], key=str)


async def test_said_again_edited_forgotten_and_restored(store):
    async with store.open():
        await store.say(CAT, MAC)
        await store.say(CAT, CLOUD)
        kept = store.id_of(CAT)
        before = store.history(kept)
        assert before[0] == ("made", MAC) and CLOUD in [ai for _, ai in before]
        await store.call("memory_forget", {"id": kept})
        assert store.history(kept) == before
        await store.call("memory_restore", {"id": kept})
        assert store.history(kept) == before
        typed = {"source": "user_turn", "chat_id": "list", "at": "2026-12-01T11:00:00Z", "site": None, "fragment": None}
        edited = await store.call(
            "memory_edit", {"id": kept, "content": "The user has two cats."}, OTHER, **{"skink/provenance": typed}
        )
    assert store.history(edited["memory"]["id"]) == [*before, ("seen", OTHER)]


async def test_the_same_fact_is_joined_and_a_changed_one_is_not(store):
    store.relationship = "duplicate"
    async with store.open():
        await store.say(CAT, MAC)
        await store.say("The user owns a cat.", CLOUD)
        [kept] = [r for r in store.records() if r["status"] == "active"]
        assert ("made", MAC) == store.history(kept["id"])[0]
        store.relationship = "conflict"
        await store.say("The user has no cat.", OTHER)
    [new] = [r for r in store.records() if r["status"] == "active"]
    assert new["content"] == "The user has no cat."
    assert store.history(new["id"]) == [("made", OTHER)]


async def test_clearing_browsing_leaves_no_line(store):
    async with store.open():
        await store.say(CAT, MAC)
        await store.say("The user visited chess.example.", source="observed", site="https://chess.example")
        visit = store.id_of("The user visited chess.example.")
        await store.call("memory_seen", {"ids": [visit, store.id_of(CAT)]}, CLOUD)
        assert visit in {line["memory"] for line in store.lines()}
        await store.call("memory_clear_browsing", {})
        assert {line["memory"] for line in store.lines()} == {store.id_of(CAT)}
        # A chat that recalled it just before can't bring its line back.
        await store.call("memory_seen", {"ids": [visit]}, OTHER)
    assert visit not in (store.folder / "ai-history.jsonl").read_text()


async def test_deleted_by_description_leaves_no_line(store):
    async with store.open():
        await store.say(CAT, MAC)
        cat = store.id_of(CAT)
        await store.call("delete", {"query": CAT}, MAC)
        if store.records()[0]["status"] != "deleted":
            pytest.fail("nothing was deleted, so this shows nothing")
    assert store.history(cat) == [] and cat not in (store.folder / "ai-history.jsonl").read_text()


async def test_the_line_is_there_before_the_ai_is_asked(store):
    """So that a crash at any later moment can't hide that it was."""
    seen_then: list[list] = []
    async with store.open():
        await store.say(CAT, MAC)
        cat = store.id_of(CAT)
        store.on_question = lambda: seen_then.append(store.history(cat))
        await store.say(DOG, CLOUD)
    assert seen_then[0] == [("made", MAC)]  # whether it's a memory: shows none
    assert ("seen", CLOUD) in seen_then[1]


async def test_a_crash_before_and_after_the_line_of_a_new_memory(store, monkeypatch):
    def crash(*_):
        raise RuntimeError("the power went")

    async with store.open():
        await store.say(CAT, MAC)
        for where in ("saving", "saved"):  # before its line; after it and the save
            with monkeypatch.context() as patch:
                patch.setattr(ai_history.AIHistory, where, crash)
                with contextlib.suppress(AssertionError):
                    await store.say(f"{DOG} {where}", CLOUD)
    ids = {r["id"] for r in store.records()}
    # No memory is there without its line.
    for record in store.records():
        assert store.history(record["id"])[0][0] == "made", record["content"]
    # And the line of one that never got saved goes at the next start.
    path = store.folder / "ai-history.jsonl"
    stray = {"memory": "0" * 32, "kind": "made", "at": "2026-12-01T00:00:00.000Z", "ai": CLOUD}
    with path.open("a") as file:
        file.write(json.dumps(stray) + "\n" + '{"memory": "cut sh')
    ai_history._open.clear()
    async with store.open():
        await store.call("memory_seen", {"ids": [store.id_of(CAT)]}, OTHER)
    assert {line["memory"] for line in store.lines()} <= ids
    assert ("seen", OTHER) in store.history(store.id_of(CAT))


async def test_a_line_cut_short_costs_only_itself(store):
    async with store.open():
        await store.say(CAT, MAC)
        cat = store.id_of(CAT)
        with (store.folder / "ai-history.jsonl").open("a") as file:
            file.write('{"memory": "' + cat)
        await store.call("memory_seen", {"ids": [cat]}, CLOUD)
    assert store.history(cat) == [("made", MAC), ("seen", CLOUD)]


async def test_noting_does_not_wait_for_a_save_and_survives_it(store):
    """A save reads the memories, waits for its AI and writes them all back."""
    async with store.open():
        await store.say(CAT, MAC)
        cat = store.id_of(CAT)
        store.hold, store.asked = asyncio.Event(), asyncio.Event()
        saving = asyncio.create_task(store.say(DOG, MAC))
        await asyncio.wait_for(store.asked.wait(), 10)
        # This client reads no answer while its AI thinks, so look at the file.
        noting = asyncio.create_task(store.call("memory_seen", {"ids": [cat]}, CLOUD))
        for _ in range(500):
            if ("seen", CLOUD) in store.history(cat):
                break
            await asyncio.sleep(0.01)
        assert ("seen", CLOUD) in store.history(cat) and not saving.done()
        store.hold.set()
        await asyncio.gather(saving, noting)
    assert ("seen", CLOUD) in store.history(cat)


async def test_many_at_once_with_deletes(store):
    async with store.open():
        for number in range(6):
            await store.say(f"The user has cat {number}.", MAC)
        await store.say("The user visited chess.example.", source="observed", site="https://chess.example")
        ids = [r["id"] for r in store.records()]
        ais = [{**CLOUD, "model": f"m{n}"} for n in range(8)]
        await asyncio.gather(
            *(store.call("memory_seen", {"ids": ids}, ai) for ai in ais),
            store.call("memory_clear_browsing", {}), store.say(DOG, MAC),
        )
    left = {r["id"] for r in store.records()}
    assert {line["memory"] for line in store.lines()} <= left
    for memory_id in ids[:6]:
        assert {("seen", ai["model"]) for ai in ais} <= {(k, ai["model"]) for k, ai in store.history(memory_id) if ai}


def test_threads_lose_nothing(tmp_path):
    history = ai_history.AIHistory(tmp_path)
    threads = [
        threading.Thread(target=history.note, args=([f"m{i}" for i in range(20)], "seen", {**CLOUD, "model": f"a{n}"}))
        for n in range(10)
    ]
    [t.start() for t in threads], [t.join() for t in threads]
    fresh = ai_history.AIHistory(tmp_path)
    assert all(len(fresh.of(f"m{i}")) == 10 for i in range(20))


async def test_a_disk_that_refuses_it_stops_nothing(store, monkeypatch, capsys):
    def full(*_, **__):
        raise OSError(28, "No space left on device", str(store.folder / "ai-history.jsonl"))

    async with store.open():
        await store.say(CAT, MAC)
        cat = store.id_of(CAT)
        with monkeypatch.context() as patch:
            patch.setattr(ai_history, "append_private", full)
            assert await store.call("memory_seen", {"ids": [cat]}, CLOUD) == {"noted": False}
            assert (await store.say(DOG, CLOUD))["stored"] is True
        said = capsys.readouterr().err
        assert "No space left" in said
        assert not any(word in said for word in (cat, CAT, "acme", "big", str(store.folder)))
        assert store.history(cat) == [("made", MAC)]
        # Tried again with the next one.
        await store.call("memory_seen", {"ids": [cat]}, OTHER)
    assert store.history(cat) == [("made", MAC), ("seen", CLOUD), ("seen", OTHER)]
    assert store.history(store.id_of(DOG))[0] == ("made", CLOUD)


async def test_exports_do_not_have_it_and_imports_start_unknown(store, tmp_path_factory):
    async with store.open():
        await store.say(CAT, CLOUD)
    bundle = json.dumps(export_bundle(store.folder))
    assert "acme" not in bundle and "ai_history" not in bundle and "ai-history" not in bundle
    other = Store(tmp_path_factory.mktemp("other"))
    import_bundle(json.loads(bundle), other.folder)
    assert [r["content"] for r in other.records()] == [CAT] and other.lines() == []


def _older_skink_saves(folder: Path, *names: str) -> None:
    """What Release 6 leaves: the same files without the field it doesn't know."""
    for name in names:
        data = json.loads((folder / name).read_text())
        del data["ai_history"]
        (folder / name).write_text(json.dumps(data, indent=2))
    ai_history._open.clear()


@pytest.mark.parametrize(
    "saved", [("raw.json",), ("canonical.json",), ("raw.json", "canonical.json")], ids=["a question", "a mark", "a memory"]
)
async def test_an_older_skink_in_between_is_marked_once(store, saved):
    async with store.open():
        await store.say(CAT, MAC)
    cat = store.id_of(CAT)
    ai_history._open.clear()
    async with store.open():
        pass
    assert store.history(cat) == [("made", MAC)]  # no gap between two newer ones
    _older_skink_saves(store.folder, *saved)
    for _ in range(2):
        async with store.open():
            pass
    async with store.open():
        await store.call("memory_seen", {"ids": [cat]}, CLOUD)
    assert store.history(cat) == [("made", MAC), ("gap", None), ("seen", CLOUD)]


def test_a_question_that_does_not_say_what_it_shows_is_never_asked(monkeypatch, every_question_says_what_it_shows):
    asked = []
    monkeypatch.setattr(model_calls, "_client_completer", lambda *a: asked.append(a) or "{}")
    with pytest.raises(ai_history.Undeclared):
        model_calls.completion(model="client", messages=[{"role": "user", "content": "x"}])
    assert not asked and every_question_says_what_it_shows
    every_question_says_what_it_shows.clear()
    with ai_history.showing(()):
        model_calls.completion(model="client", messages=[{"role": "user", "content": "x"}])
    assert asked


async def test_no_ai_is_offered_it(store):
    async with store.open():
        tools = {tool.name: tool for tool in (await store.session.list_tools()).tools}
    assert tools["memory_seen"].meta == tools["memory_list"].meta


@pytest.mark.skipif("SKINK_MEMORY_RELEASE_6" not in os.environ, reason="needs a checkout of Release 6's service")
async def test_release_6_opens_the_folder(store):
    """SKINK_MEMORY_RELEASE_6 is the `src` folder of that checkout."""
    async with store.open():
        await store.say(CAT, MAC)
    script = (
        "import sys, json; from pathlib import Path; import skink_memory; from skink_memory.engine import recall_strategies\n"
        "recall_strategies.embed_texts = lambda m, t: [[1.0, 0.0] for _ in t]\n"
        "from skink_memory.backends import build_memory_system, DEFAULT_EMBEDDING\n"
        "m = build_memory_system('milamem', storage_dir=Path(sys.argv[1]), llm='none', embedding=DEFAULT_EMBEDDING)\n"
        "m.retain(content='The user has a dog.', metadata={'skink/provenance': {'source': 'agent_saved', 'chat_id': 'c', 'at': '2026-12-02T10:00:00Z'}})\n"
        "print(skink_memory.__file__); print(m.recall('pets'))"
    )
    source = os.environ["SKINK_MEMORY_RELEASE_6"]
    ran = subprocess.run(
        [sys.executable, "-c", script, str(store.folder)], capture_output=True, text=True, timeout=180,
        env=os.environ | {"PYTHONPATH": source},
    )
    assert ran.returncode == 0, ran.stderr
    assert source in ran.stdout and CAT in ran.stdout and DOG in ran.stdout
    ai_history._open.clear()
    async with store.open():
        pass
    assert store.history(store.id_of(CAT)) == [("made", MAC), ("gap", None)]
    assert store.history(store.id_of(DOG)) == [("gap", None)]

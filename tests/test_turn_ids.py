"""A message sent again under its ID is saved once (SKK-556).

The client can lose the answer to a save: the app quits, or stops waiting.
It then sends the message again, and only the ID says that it's the same one.
Everyone here is made up, and the models are scripted.
"""

from __future__ import annotations

import json
import os
import re
import stat
from pathlib import Path

import mcp.types as types
import pytest
from mcp.shared.memory import create_connected_server_and_client_session

from skink_memory.agent_maps import AgentMapStore
from skink_memory.engine import recall_strategies, same_thing
from skink_memory.engine.design.retain import lifecycle
from skink_memory.engine.keep import KeepVerdict, RulesVerdict
from skink_memory.engine.milamem import MilaMemConfig, MilaMemMemorySystem
from skink_memory.server import build_server

ONE, TWO = "1" * 32, "2" * 32
LATER = "2026-12-01T11:00:00.000Z"  # than what say() sends


class Service:
    """The service on one folder. Another on the same folder is a restart."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.engine = MilaMemMemorySystem(
            config=MilaMemConfig(
                name="turns",
                raw_store_path=str(folder / "raw.json"),
                canonical_store_path=str(folder / "canonical.json"),
                recall_strategy={"kind": "semantic"},
                keep_judge={"enabled": True},
            ),
            storage_dir=folder,
        )
        self.server = build_server(self.engine, AgentMapStore(folder))

    async def call(self, name: str, arguments: dict, **meta) -> types.CallToolResult:
        async with create_connected_server_and_client_session(self.server) as client:
            params = {"name": name, "arguments": arguments, "_meta": meta}
            request = types.CallToolRequest(method="tools/call", params=types.CallToolRequestParams.model_validate(params))
            return await client.send_request(types.ClientRequest(request), types.CallToolResult)

    async def say(self, content: str, turn: object = None, chat: str = "a", at: str = "2026-12-01T10:00:00.000Z", **arguments):
        provenance = {"source": "user_turn", "chat_id": chat, "at": at, "site": None, "fragment": None}
        meta = {"skink/provenance": provenance} | ({} if turn is None else {"skink/turn_id": turn})
        result = await self.call("retain", {"content": content, **arguments}, **meta)
        return "refused" if result.isError else result.structuredContent

    def raw(self) -> list[str]:
        return [record.content for record in self.engine._load_raw_store().records]

    def kept(self) -> list[str]:
        return [r.content for r in self.engine._load_canonical_store().records if r.status == "active"]


@pytest.fixture
def judge(monkeypatch: pytest.MonkeyPatch) -> dict:
    """What the model says of a message. Nothing resembles anything else."""
    says: dict = {"asked": []}

    def judged(content, config):
        says["asked"].append(content)
        return says.get(content, KeepVerdict(keep=True, facts=[content]))

    seen: list[str] = []

    def embed(model, texts):
        for text in texts:
            if text not in seen:
                seen.append(text)
        return [[float(i == seen.index(text)) for i in range(50)] for text in texts]

    monkeypatch.setattr(lifecycle, "judge_keep", judged)
    monkeypatch.setattr(recall_strategies, "embed_texts", embed)
    monkeypatch.setattr(same_thing, "judge_same_thing", lambda model, new, earlier: [])
    return says


async def test_the_same_message_is_saved_once(tmp_path, judge):
    service = Service(tmp_path)
    first = await service.say("I like birch.", ONE)
    assert first == {"stored": True}
    assert await service.say("I like birch.", ONE) == first
    assert await Service(tmp_path).say("I like birch.", ONE, late=True) == first
    assert (service.raw(), service.kept()) == (["I like birch."], ["I like birch."])
    assert judge["asked"] == ["I like birch."], "nobody has to judge it again"


async def test_the_service_says_that_it_knows_ids(tmp_path):
    async with create_connected_server_and_client_session(Service(tmp_path).server) as client:
        listed = {tool.name: tool.meta for tool in (await client.list_tools()).tools}
    assert listed.pop("retain") == {"skink/turn_id": True}
    assert not any(listed.values())


async def test_words_said_twice_are_two_messages(tmp_path, judge):
    service = Service(tmp_path)
    for turn in (ONE, TWO, None, None):
        assert await service.say("I like birch.", turn) == {"stored": True}
    assert len(service.raw()) == 4


async def test_a_message_that_says_nothing_is_kept_once(tmp_path, judge):
    judge["Hello?"] = KeepVerdict(keep=False, facts=[])
    service = Service(tmp_path)
    for _ in range(2):
        assert await service.say("Hello?", ONE) == {"stored": True, "kept": False}
    assert (service.raw(), service.kept()) == (["Hello?"], [])


async def test_what_nobody_judged_is_judged_again(tmp_path, judge):
    service = Service(tmp_path)
    judge["I like birch."] = RulesVerdict(keep=False, reason="rules", unjudged=True)
    assert (await service.say("I like birch.", ONE))["stored"] is False
    del judge["I like birch."]
    assert await service.say("I like birch.", ONE) == {"stored": True}
    assert service.kept() == ["I like birch."]


async def test_too_late_stays_too_late(tmp_path, judge):
    service = Service(tmp_path)
    await service.say("I like birch.")
    first = await service.say("I like birch.", ONE, late=True)  # the store has this message already
    assert first["reason"].startswith("Too late")
    assert await service.say("I like birch.", ONE) == first
    assert service.raw() == ["I like birch."]


async def test_a_late_fact_is_saved_once(tmp_path, judge):
    service = Service(tmp_path)
    await service.say("I like maple.", TWO, at=LATER)
    for sent in (service, service, Service(tmp_path)):
        assert await sent.say("I like birch.", ONE, late=True) == {"stored": True}
    assert service.raw() == ["I like maple.", "I like birch."]


async def test_too_late_is_no_answer_until_it_is_noted(tmp_path, judge, monkeypatch):
    from skink_memory import turns

    def full(*args, **kwargs):
        raise OSError("No space left on device")

    service = Service(tmp_path)
    await service.say("I like birch.")
    with monkeypatch.context() as patch:
        patch.setattr(turns, "write_private", full)
        said = await service.say("I like birch.", ONE, late=True)
    assert said == {"stored": False, "reason": "The memory couldn't be saved."}, "it can't promise to say so again"
    assert (await service.say("I like birch.", ONE, late=True))["reason"].startswith("Too late")
    assert (await Service(tmp_path).say("I like birch.", ONE))["reason"].startswith("Too late")


async def test_a_retry_does_not_undo_what_came_since(tmp_path, judge):
    service = Service(tmp_path)
    await service.say("I like birch.", ONE)
    memory = service.engine._load_canonical_store().records[0].id
    await service.call("memory_forget", {"id": memory})
    before = (tmp_path / "canonical.json").read_bytes()
    assert await Service(tmp_path).say("I like birch.", ONE) == {"stored": True}
    assert (tmp_path / "canonical.json").read_bytes() == before


@pytest.mark.parametrize("turn", ["", "1" * 31, "1" * 33, "G" * 32, "A" * 32, "1" * 32 + "\n", 7, ["1" * 32]])
async def test_an_id_of_another_form_is_refused(tmp_path, judge, turn):
    service = Service(tmp_path)
    provenance = {"source": "user_turn", "chat_id": "a", "at": "2026-12-01T10:00:00Z", "site": None, "fragment": None}
    result = await service.call("retain", {"content": "I like birch."}, **{"skink/provenance": provenance, "skink/turn_id": turn})
    assert result.isError and service.raw() == []
    assert str(turn) not in result.content[0].text or turn == ""


async def test_an_id_of_another_task_is_refused(tmp_path, judge):
    service = Service(tmp_path)
    await service.say("I like birch.", ONE)
    assert await service.say("I like birch.", ONE, chat="b") == "refused"
    assert len(service.raw()) == 1


async def test_the_id_is_nowhere_else(tmp_path, judge, capfd):
    service = Service(tmp_path)
    await service.say("I like birch.", ONE)
    holding = [p.name for p in tmp_path.rglob("*") if p.is_file() and ONE in p.read_text(errors="replace")]
    assert holding == ["turns.json"]
    assert "birch" not in (tmp_path / "turns.json").read_text()
    if os.name != "nt":
        assert stat.S_IMODE((tmp_path / "turns.json").stat().st_mode) == 0o600
    recalled = await service.call("recall", {"query": "birch"})
    assert ONE not in recalled.model_dump_json() and ONE not in "".join(capfd.readouterr())


class Crash(BaseException):
    """The process is gone at once: nothing after it runs."""


STEPS = ("plan", "raw", "canonical", "done")


def crash_after(service: Service, step: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from skink_memory import turns

    if step in ("raw", "canonical"):
        real = getattr(service.engine, f"_save_{step}_store")

        def saved(store):
            real(store)
            raise Crash

        monkeypatch.setattr(service.engine, f"_save_{step}_store", saved)
        return
    write, writes = turns.write_private, []

    def written(path, data, **how):
        write(path, data, **how)
        writes.append(path)
        if len(writes) == (1 if step == "plan" else 2):
            monkeypatch.setattr(turns, "write_private", write)
            raise Crash

    monkeypatch.setattr(turns, "write_private", written)


def retain(service: Service, content: str, turn: str) -> str:
    """As the server does, but a crash here ends only this call."""
    from skink_memory.turns import Turns

    metadata = {"skink/provenance": {"source": "user_turn", "chat_id": "a", "at": "2026-12-01T10:00:00.000Z", "site": None, "fragment": None}}
    turns = Turns(service.folder, service.engine)
    turns.settle()
    return turns.once(turn, "a", lambda: service.engine.retain(content, metadata=metadata))


@pytest.mark.parametrize("step", STEPS)
async def test_a_crash_at_any_step_saves_it_once(tmp_path, judge, monkeypatch, step):
    service = Service(tmp_path)
    await service.say("I like maple.", TWO)
    crash_after(service, step, monkeypatch)
    with pytest.raises(Crash):
        retain(service, "I like birch.", ONE)
    again = Service(tmp_path)
    assert await again.say("I like birch.", ONE) == {"stored": True}
    assert again.raw() == again.kept() == ["I like maple.", "I like birch."]
    assert len(judge["asked"]) == (3 if step in ("plan", "raw") else 2)


async def test_deleting_it_after_a_crash_is_not_undone(tmp_path, judge, monkeypatch):
    """Whatever is written first after a crash, the save before it counts."""
    service = Service(tmp_path)
    crash_after(service, "canonical", monkeypatch)
    with pytest.raises(Crash):
        retain(service, "I like birch.", ONE)
    again = Service(tmp_path)
    await again.call("consolidate", {})
    store = again.engine._load_canonical_store()
    store.records.clear()
    again.engine._save_canonical_store(store)
    assert await again.say("I like birch.", ONE) == {"stored": True}
    assert again.kept() == []


async def test_a_save_that_fails_can_be_tried_again(tmp_path, judge, monkeypatch):
    service = Service(tmp_path)

    def full(store):
        raise OSError("No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(service.engine, "_save_canonical_store", full)
        assert await service.say("I like birch.", ONE) == {"stored": False, "reason": "The memory couldn't be saved."}
    assert service.raw() == [], "half of it was left"
    assert await service.say("I like birch.", ONE) == {"stored": True}
    assert service.raw() == service.kept() == ["I like birch."]


async def test_ids_are_kept_for_eight_days(tmp_path, judge, monkeypatch):
    from skink_memory import turns

    now = [1_800_000_000.0]
    monkeypatch.setattr(turns, "now", lambda: now[0])
    service = Service(tmp_path)
    await service.say("I like birch.", ONE)
    index = tmp_path / "turns.json"
    now[0] -= 30 * 86400  # the clock is set back
    await service.say("I like maple.", TWO)
    now[0] += 30 * 86400 + 7.9 * 86400
    await service.say("I like birch.", ONE)
    assert len(service.raw()) == 2 and set(json.loads(index.read_text())["turns"]) == {ONE}, "the other is 37 days old"
    now[0] += 0.2 * 86400
    await service.say("I like oak.", "3" * 32)
    assert set(json.loads(index.read_text())["turns"]) == {"3" * 32}


async def test_a_damaged_index_stops_nothing(tmp_path, judge):
    for damaged in ("{", "[]", '{"turns": {"x": 1}}', '{"turns": 5}'):
        (tmp_path / "turns.json").write_text(damaged)
        assert await Service(tmp_path).say("I like birch.", ONE) == {"stored": True}
        assert re.search(ONE, (tmp_path / "turns.json").read_text())


async def test_an_index_that_cannot_be_read_is_not_an_empty_one(tmp_path, judge, monkeypatch):
    await Service(tmp_path).say("I like birch.", ONE)
    index, service = tmp_path / "turns.json", Service(tmp_path)
    before, read = index.read_bytes(), Path.read_bytes

    def broken(path):
        if path == index:
            raise OSError("Input/output error")
        return read(path)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_bytes", broken)
        for turn in (TWO, None):
            assert await service.say("I like maple.", turn) == {"stored": False, "reason": "The memory couldn't be saved."}
        assert (await service.call("delete", {"query": "birch"})).isError
    assert (index.read_bytes(), service.raw()) == (before, ["I like birch."]), "something was changed"
    assert await service.say("I like maple.", TWO, at=LATER) == {"stored": True}
    assert await service.say("I like birch.", ONE) == {"stored": True}
    assert service.raw() == ["I like birch.", "I like maple."]

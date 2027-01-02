"""Replays the calls Skink's agent makes to this service.

tests/fixtures/memory_calls.json is a recording by the agent's own tests: what it
sends in nine situations. Here each call goes, as it was sent, to the real service
in a process of its own, with an empty folder, a scripted AI and word counts in
place of the embedding model. The `answer` beside a recorded call came from a
stand-in, so it's not used, except that null means the service was cut off.

If a test here fails after a change to this service, the agent can no longer count
on what it does today. CONTRIBUTING.md says how to copy a newer recording.
"""

from __future__ import annotations

import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

RECORDING = Path(__file__).parent / "fixtures" / "memory_calls.json"
CASES = json.loads(RECORDING.read_text(encoding="utf-8"))["cases"]
WAIT_S = 60

PORTO, CELLO, FORGET = "My sister lives in Porto.", "I play the cello.", "Forget where my sister lives."
# What the AI writes down for each message.
FACTS = {
    PORTO: "The user's sister lives in Porto.",
    CELLO: "The user plays the cello.",
    FORGET: "The user asked to forget where their sister lives.",
}
STORED = {"stored": True}
NOT_JUDGED = {"stored": False, "reason": "Not judged yet: no model answered."}

# The service as it's installed. Texts that share words are alike.
SERVICE = """
import re, sys, zlib
from skink_memory.engine import recall_strategies

def embed_texts(model, texts):
    vectors = []
    for text in texts:
        vector = [0.0] * 512
        for word in re.findall(r"[a-z]+", text.lower()):
            vector[zlib.crc32(word.encode()) % 512] = 1.0
        vectors.append(vector)
    return vectors

recall_strategies.embed_texts = embed_texts
from skink_memory.cli import main
main(sys.argv[1:])
"""


def sent(name: str) -> list[dict]:
    """A case's calls, with a value for each placeholder."""

    def value(match: re.Match[str]) -> str:
        what, number = match[1], int(match[2])
        if what == "time of step":
            return f"2026-12-01T10:{number:02d}:00.000Z"
        return f"{number:032x}" if what == "message" else f"chat-{number}"

    text = re.sub(r"<(time of step|chat|message) (\d+)>", value, json.dumps(CASES[name]["calls"]))
    assert "<" not in text, "a placeholder this test doesn't know"
    return json.loads(text)


class Service:
    """One process of the service, and the AI that answers its questions."""

    def __init__(self, folder: Path) -> None:
        self.unanswered: set[str] = set()  # messages the AI fails on
        self.held: set[str] = set()  # messages it is still thinking about
        self.waiting: list[dict] = []  # its questions about those
        self.replies: dict[int, dict] = {}
        self.serial = 0
        self.errors = folder.with_name(folder.name + ".log")
        env = {name: value for name, value in os.environ.items() if name != "PYTHONPATH"}
        command = [sys.executable, "-c", SERVICE, "--storage", str(folder), "--llm", "client"]
        with open(self.errors, "a") as errors:
            self.process = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors, encoding="utf-8",
                env=env | {"HF_HUB_OFFLINE": "1"},
            )
        self.lines: queue.Queue[str] = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()
        client = {"protocolVersion": "2025-06-18", "capabilities": {"sampling": {}},
                  "clientInfo": {"name": "replay", "version": "1"}}
        self.reply(self.send("initialize", client))
        self._write({"method": "notifications/initialized"})

    def _read(self) -> None:
        for line in self.process.stdout:
            self.lines.put(line)
        self.lines.put("")

    def _write(self, message: dict) -> None:
        self.process.stdin.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
        self.process.stdin.flush()

    def send(self, method: str, params: dict) -> int:
        self.serial += 1
        self._write({"id": self.serial, "method": method, "params": params})
        return self.serial

    def until(self, done) -> None:
        deadline = time.monotonic() + WAIT_S
        while not done():
            try:
                line = self.lines.get(timeout=max(0, deadline - time.monotonic()))
            except queue.Empty:
                pytest.fail("the service didn't answer in time")
            assert line, f"the service ended: {self.errors.read_text()[-2000:]}"
            message = json.loads(line)
            if message.get("method") == "sampling/createMessage":
                self._think(message)
            elif "id" in message:
                self.replies[message["id"]] = message

    def _think(self, question: dict) -> None:
        system = question["params"]["systemPrompt"]
        text = question["params"]["messages"][-1]["content"]["text"]
        if "KeepVerdict" in system:
            message = text.removeprefix("Message:\n")
            if message in self.held:
                self.waiting.append(question)
                return
            if message in self.unanswered:
                self._write({"id": question["id"], "error": {"code": -32603, "message": "The AI failed."}})
                return
            answer = {"keep": True, "facts": [FACTS[message]]}
        elif "SameThingVerdict" in system:
            new, earlier = text.removeprefix("NEW: ").split("\nEARLIER:\n")
            lines = list(enumerate(earlier.splitlines(), 1))
            about = [number for number, line in lines if new == FACTS[FORGET] and FACTS[PORTO] in line]
            other = [number for number, _ in lines if number not in about]
            answer = {"new_is_about": "scripted", "something_else": other, "still_true": [], "changed": about}
        else:
            answer = {"relationship": "unrelated"}
        content = {"type": "text", "text": json.dumps(answer)}
        self._write({"id": question["id"], "result": {"role": "assistant", "content": content, "model": "scripted"}})

    def release(self) -> None:
        self.held.clear()
        waiting, self.waiting = self.waiting, []
        for question in waiting:
            self._think(question)

    def reply(self, asked: int) -> dict:
        self.until(lambda: asked in self.replies)
        reply = self.replies[asked]
        assert "result" in reply, reply
        return reply["result"]

    def answer(self, asked: int) -> dict:
        """What a tool call returned. Scores are the embedder's, so only that
        there is one counts."""
        result = self.reply(asked)
        assert not result.get("isError"), result
        answer = result["structuredContent"]
        for memory in answer.get("memories", []):
            assert "id" in memory or isinstance(memory.pop("score"), float)
        return answer

    def call(self, params: dict) -> dict:
        return self.answer(self.send("tools/call", params))

    def kill(self) -> None:
        self.process.kill()
        self.process.wait(timeout=WAIT_S)
        self.process.stdin.close()


class Person:
    """One person's folder, over as many processes as a case has."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.service: Service | None = None
        self.number = 0

    def start(self, number: int) -> Service:
        if number != self.number:
            self.end()
            self.service, self.number = Service(self.folder), number
        return self.service

    def end(self) -> None:
        if self.service:
            self.service.kill()
            self.service = None

    def play(self, calls: list[dict], cut_off: str | None = None) -> list[dict | None]:
        """Each call's answer, one call after another. A call the recording has
        no answer to ends the process, `cut_off` before or after it's saved."""
        answers: list[dict | None] = []
        for call in calls:
            service = self.start(call["service"])
            if call["answer"] is not None:
                answers.append(service.call(call["params"]))
                continue
            if cut_off == "before":
                service.held.add(call["params"]["arguments"]["content"])
                service.send("tools/call", call["params"])
                service.until(lambda: service.waiting)
            else:
                assert service.call(call["params"]) == STORED
            self.end()
            answers.append(None)
        return answers

    def raw(self) -> list[str]:
        """The messages in the store, in the order they were saved."""
        return [record["content"] for record in json.loads((self.folder / "raw.json").read_text())["records"]]

    def memories(self) -> list[dict]:
        """The memories in the store, as recall gives them, by when they were said."""
        records = json.loads((self.folder / "canonical.json").read_text())["records"]
        assert all(record["status"] == "active" for record in records)
        for record in records:
            [message] = [message for message, fact in FACTS.items() if fact == record["content"]]
            assert record["metadata"]["skink/derived_from"] == {"content": message}
        found = [
            memory(record["content"], record["metadata"]["skink/provenance"],
                   checked="skink/checked" in record["metadata"],
                   forgotten="skink/forgotten" in record["metadata"],
                   matched_forget=record["metadata"].get("skink/matched_forget") is True)
            for record in records
        ]
        return sorted(found, key=lambda found: found["provenance"]["at"])

    def recalled(self, query: str, **arguments) -> list[dict]:
        answer = self.service.call({"name": "recall", "arguments": {"query": query, "top_k": 10, **arguments}})
        return sorted(answer["memories"], key=lambda found: found["provenance"]["at"])

    def listed(self) -> list[str]:
        """The person's own list, newest first."""
        answer = self.service.call({"name": "memory_list", "arguments": {}})
        return [found["content"] for found in answer["memories"]]


def memory(content: str, provenance: dict, **marks: bool) -> dict:
    return {"content": content, "provenance": provenance, **{name: True for name, on in marks.items() if on}}


def kept(calls: list[dict], message: str, **marks: bool) -> dict:
    """The memory a recorded message becomes, with the provenance it was sent with."""
    saves = [call["params"] for call in calls if call["params"]["arguments"].get("content") == message]
    [provenance] = {json.dumps(save["_meta"]["skink/provenance"]) for save in saves}
    return memory(FACTS[message], json.loads(provenance), **{"checked": True, **marks})


@pytest.fixture
def person(tmp_path: Path):
    person = Person(tmp_path / "memory")
    yield person
    person.end()


def found(*memories: dict) -> dict:
    return {"memories": list(memories)}


def test_every_recorded_case_has_a_test():
    """A newer recording can have more."""
    missing = [name for name in CASES if f"test_{name}" not in globals()]
    assert CASES and not missing


def test_typed(person):
    calls = sent("typed")
    assert person.play(calls) == [found(), STORED]
    cello = kept(calls, CELLO)
    assert (person.raw(), person.memories()) == ([CELLO], [cello])
    # An online AI is given it from now on.
    assert person.service.call(calls[0]["params"]) == found(cello)


def test_typed_to_local_ai(person):
    calls = sent("typed_to_local_ai")
    assert person.play(calls) == [found(), STORED]
    cello = kept(calls, CELLO)
    assert (person.raw(), person.memories()) == ([CELLO], [cello])
    assert person.service.call(calls[0]["params"]) == found(cello)
    assert person.recalled(CELLO, checked_only=True) == [cello], "the AI on this computer checked it too"


@pytest.mark.parametrize("cut_off", ["before", "after"])
def test_sent_again_after_a_crash(person, cut_off):
    calls = sent("sent_again_after_a_crash")
    porto, cello = kept(calls, PORTO), kept(calls, CELLO)
    earlier = found(porto) if cut_off == "after" else found()
    assert person.play(calls, cut_off) == [found(), None, earlier, STORED, STORED]
    assert (person.raw(), person.memories()) == ([PORTO, CELLO], [porto, cello])
    assert person.recalled(PORTO, checked_only=True) == [porto, cello]


def test_sent_again_when_not_judged(person):
    calls = sent("sent_again_when_not_judged")
    person.start(1).unanswered.add(PORTO)
    assert person.play(calls[:2]) == [found(), NOT_JUDGED]
    assert not (person.folder / "raw.json").exists(), "it can hold a password"
    person.service.unanswered.clear()
    assert person.play(calls[2:]) == [found(), STORED, STORED]
    porto, cello = kept(calls, PORTO), kept(calls, CELLO)
    assert (person.raw(), person.memories()) == ([PORTO, CELLO], [porto, cello])
    assert person.recalled(PORTO, checked_only=True) == [porto, cello]


def test_try_again(person):
    calls = sent("try_again")
    porto, cello = kept(calls, PORTO), kept(calls, CELLO)
    # The one that failed isn't saved, so nothing is found for the next.
    assert person.play(calls) == [found(), found(), STORED, found(cello), STORED]
    assert (person.raw(), person.memories()) == ([CELLO, PORTO], [porto, cello])
    assert person.recalled(PORTO, checked_only=True) == [porto, cello]
    assert person.listed() == [FACTS[CELLO], FACTS[PORTO]], "it counts from when it was first typed"


def test_restart_before_memory_started(person):
    calls = sent("restart_before_memory_started")
    assert person.play(calls) == [STORED]
    porto = kept(calls, PORTO)
    assert (person.raw(), person.memories()) == ([PORTO], [porto])
    assert person.recalled(PORTO, checked_only=True) == [porto]


@pytest.mark.parametrize("cut_off", ["before", "after"])
def test_restart_while_saving(person, cut_off):
    calls = sent("restart_while_saving")
    assert person.play(calls, cut_off) == [found(), None, STORED]
    porto = kept(calls, PORTO)
    assert (person.raw(), person.memories()) == ([PORTO], [porto])
    assert person.recalled(PORTO, checked_only=True) == [porto]


def test_forget(person):
    calls = sent("forget")
    porto = kept(calls, PORTO)
    assert person.play(calls) == [found(), STORED, found(porto), STORED]
    porto, request = kept(calls, PORTO, forgotten=True), kept(calls, FORGET, matched_forget=True)
    assert (person.raw(), person.memories()) == ([PORTO, FORGET], [porto, request])
    # The AI is told not to bring it up, and the person isn't shown it.
    assert person.recalled(PORTO, checked_only=True) == [porto, request]
    assert person.listed() == []


@pytest.mark.parametrize("at_once", [False, True])
def test_two_tasks(person, at_once):
    calls = sent("two_tasks")
    porto, cello = kept(calls, PORTO), kept(calls, CELLO)
    if at_once:
        # The second task goes on while the AI is still judging the first's message.
        service = person.start(1)
        service.held.add(PORTO)
        first = [service.call(calls[0]["params"])]
        saving = service.send("tools/call", calls[1]["params"])
        service.until(lambda: service.waiting)
        looked_up = service.call(calls[2]["params"])
        also_saving = service.send("tools/call", calls[3]["params"])
        service.release()
        answers = [*first, service.answer(saving), looked_up, service.answer(also_saving)]
        assert answers == [found(), STORED, found(), STORED]
    else:
        assert person.play(calls) == [found(), STORED, found(porto), STORED]
    assert (person.raw(), person.memories()) == ([PORTO, CELLO], [porto, cello])
    assert person.recalled(PORTO, checked_only=True) == [porto, cello]

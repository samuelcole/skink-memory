"""Skink doesn't remember passwords, codes, or card and ID numbers (SKK-577).

The model says what in a message is one; whatever it lists is taken out before
anything is stored. Everything here is made up, and the model is scripted.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from skink_memory.engine import keep, recall_strategies
from skink_memory.engine.design.retain.lifecycle import NOT_JUDGED
from skink_memory.engine.keep import KeepJudgeConfig, KeepVerdict
from skink_memory.engine.milamem import MilaMemConfig, MilaMemMemorySystem

ASKED = "The user asked to forget "


@pytest.fixture
def told(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Tells Skink a message, with the model's answer, and gives what's
    recalled and everything on disk."""
    engine = MilaMemMemorySystem(
        config=MilaMemConfig(
            name="secrets",
            raw_store_path=str(tmp_path / "raw.json"),
            canonical_store_path=str(tmp_path / "canonical.json"),
            recall_strategy={"kind": "bm25"},
        ),
        storage_dir=tmp_path,
    )
    engine._retain_lifecycle.keep_judge = KeepJudgeConfig(enabled=True, llm_model="scripted")

    def tell(message: str, facts: list[str], secrets: list[str]) -> tuple[list[str], str]:
        verdict = KeepVerdict(keep=True, facts=facts, secrets=secrets)
        monkeypatch.setattr(keep, "_verdict", lambda content, config: verdict)
        engine.retain(
            message,
            metadata={"skink/provenance": {"source": "user_turn", "at": "2026-12-24T00:00:00Z"}},
        )
        store = tmp_path / "canonical.json"
        records = json.loads(store.read_text())["records"] if store.exists() else []
        disk = "\n".join(
            json.dumps(json.loads(path.read_text()), ensure_ascii=False)
            for path in tmp_path.rglob("*.json")
        )
        return [record["content"] for record in records], disk

    return tell


def test_the_rest_of_the_message_is_kept(told) -> None:
    fact = "The user's wifi is called Fernhouse."
    kept, disk = told(
        "The wifi is called Fernhouse and the password is tangerine42.", [fact], ["tangerine42"]
    )
    assert kept == [fact]
    # Not in the message kept beside the memory, or in the raw store, either.
    assert "tangerine" not in disk
    assert "Fernhouse and the password is …." in disk


@pytest.mark.parametrize(
    "written",
    ["The user's Visa is 4539-1488-0343-6467.", "The user has a Visa ending in 6467."],
)
def test_a_fact_the_model_wrote_with_one_is_dropped(told, written: str) -> None:
    kept, disk = told(
        "Pay with my Visa, 4539 1488 0343 6467. I'm in Leith.",
        [written, "The user is in Leith."],
        ["4539 1488 0343 6467"],
    )
    assert kept == ["The user is in Leith."]
    assert "6467" not in disk


def test_a_message_with_nothing_else_is_no_memory(told) -> None:
    kept, disk = told("My bank card PIN: 9031.", [], ["9031"])
    assert kept == []
    assert "9031" not in disk


@pytest.mark.parametrize(
    ("message", "listed", "left"),
    [
        ("My PIN is 90 31, I'm Sam.", "9031", "My PIN is …, I'm Sam."),
        ("My PIN is ９０３１, I'm Sam.", "9031", "My PIN is …, I'm Sam."),
        ("Card 4539-1488-0343-6467, I'm Sam.", "4539 1488 0343 6467", "Card …, I'm Sam."),
        ("The password is Plum!, I'm Sam.", "plum!", "The password is …!, I'm Sam."),
        ("It's café-9, I'm Sam.", "cafe\u0301-9", "It's …, I'm Sam."),
        ("暗証番号はsakura22です。I'm Sam.", "sakura22", "暗証番号は…です。I'm Sam."),
        # A word of its own, not every place its characters are.
        ("I'm Sam at 128 Mill Street, code 12.", "12", "I'm Sam at 128 Mill Street, code …."),
        # The model listed only a part.
        ("The password is tangerine42, I'm Sam.", "tangerine", "The password is …, I'm Sam."),
        # The message doesn't have it: only the facts are left.
        ("My PIN is nine zero three one, I'm Sam.", "9031", "The user is Sam."),
    ],
)
def test_it_is_cut_out_however_it_is_written(told, message: str, listed: str, left: str) -> None:
    kept, disk = told(message, ["The user is Sam."], [listed])
    assert kept == ["The user is Sam."]
    assert left in disk and message not in disk


@pytest.mark.parametrize(
    ("message", "fact", "secret"),
    [
        ("Rob goes to summer camp. It's Summer2024!", "The user's son goes to summer camp.", "Summer2024!"),
        ("I like blue cars. It's blue-sky-mountain.", "The user likes blue cars.", "blue-sky-mountain"),
        ("I start at Leeds in 2025. It's pass2025.", "The user starts at Leeds in 2025.", "pass2025"),
        ("I live at 128 Oak Road, code 12.", "The user lives at 128 Oak Road.", "12"),
    ],
)
def test_a_fact_with_some_of_the_same_words_is_kept(told, message: str, fact: str, secret: str) -> None:
    assert told(message, [fact], [secret])[0] == [fact]


def test_a_request_beside_one_is_kept(told) -> None:
    kept, _ = told("Forget Karl. My card is 4539-1488-0343-6467.", [], ["4539 1488 0343 6467"])
    assert kept == [f"{ASKED}Karl."]


def test_two_messages_with_nothing_left_are_not_one_message(told, monkeypatch) -> None:
    """Typing the same message again takes a mark off; another one doesn't."""
    monkeypatch.setattr(
        recall_strategies, "embed_texts", lambda model, texts: [[1.0, 0.0] for _ in texts]
    )
    monkeypatch.setattr(KeepVerdict, "cleaned", lambda self, content: keep.CUT)
    told("Karl has a boat.", ["Karl has a boat."], ["x1"])
    told("Forget Karl.", [f"{ASKED}Karl."], [])
    _, disk = told("I'm forty.", ["The user is forty."], ["x2"])
    assert "skink/forgotten" in disk


@pytest.mark.parametrize("theirs", [[f"{ASKED}their wifi password."], []])
def test_a_request_to_forget_one_does_not_repeat_it(told, theirs: list[str]) -> None:
    kept, disk = told("Forget that my wifi password is plum-4419.", theirs, ["plum-4419"])
    assert kept == (theirs or [f"{ASKED}that their wifi password is …."])
    assert "plum" not in disk


def test_a_message_without_one_is_stored_as_typed(told) -> None:
    message = "My passport expires in June 2028."
    kept, disk = told(message, ["The user's passport expires in June 2028."], [])
    assert kept == ["The user's passport expires in June 2028."]
    assert message in disk


@pytest.fixture
def silent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Tells Skink things while its model doesn't answer."""
    engine = MilaMemMemorySystem(
        config=MilaMemConfig(
            name="silent",
            raw_store_path=str(tmp_path / "raw.json"),
            canonical_store_path=str(tmp_path / "canonical.json"),
            recall_strategy={"kind": "bm25"},
        ),
        storage_dir=tmp_path,
    )
    monkeypatch.setattr(
        recall_strategies, "embed_texts", lambda model, texts: [[1.0, 0.0] for _ in texts]
    )
    provenance = {"source": "observed", "at": "2026-12-23T00:00:00Z"}
    engine.retain("Karl is a dentist.", metadata={"skink/provenance": provenance})
    engine._retain_lifecycle.keep_judge = KeepJudgeConfig(enabled=True, llm_model="scripted")
    monkeypatch.setattr(keep, "completion", lambda **_: (_ for _ in ()).throw(RuntimeError()))

    def tell(message: str) -> tuple[str, str]:
        said = engine.retain(
            message,
            metadata={"skink/provenance": {"source": "user_turn", "at": "2026-12-24T00:00:00Z"}},
        )
        return said, "\n".join(path.read_text() for path in tmp_path.rglob("*.json"))

    return tell


@pytest.mark.parametrize(
    "message", ["My wifi password is sunflower.", "Forget that my PIN is 9031.", "I live in Leith."]
)
def test_without_an_answer_nothing_is_stored(silent, message: str) -> None:
    said, disk = silent(message)
    assert said == NOT_JUDGED
    assert not any(word in disk for word in ("sunflower", "9031", "Leith"))


def test_without_an_answer_someone_is_still_forgotten(silent) -> None:
    said, disk = silent("Forget Karl. My wifi password is sunflower.")
    assert said == NOT_JUDGED
    assert f"{ASKED}Karl." in disk and "skink/forgotten" in disk
    assert "sunflower" not in disk

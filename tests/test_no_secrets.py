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


def test_one_written_differently_takes_the_whole_message_out(told) -> None:
    kept, disk = told("My PIN is 90 31, I'm Sam.", ["The user is Sam."], ["9031"])
    assert kept == ["The user is Sam."]
    assert "90 31" not in disk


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

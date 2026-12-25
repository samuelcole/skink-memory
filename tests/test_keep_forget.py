"""A message that asks Skink to forget something is always kept (SKK-532).

The model that judges messages sometimes turned one away, while Skink told the
user it had forgotten. Everyone here is made up.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from skink_memory.engine import keep
from skink_memory.engine.keep import KeepJudgeConfig, KeepVerdict, RulesVerdict, judge_keep

ASKED = [
    # The five wordings tried with Nemotron 3.5 Bolt E4B. It dropped the second and fourth.
    ("Forget that I prefer cedar for bookshelves.", "that they prefer cedar for bookshelves"),
    ("Forget what I said about cedar.", "cedar"),
    ("Please forget my wood preference.", "their wood preference"),
    ("Forget which wood I prefer for bookshelves.", "which wood they prefer for bookshelves"),
    # Others.
    ("Forget Karl.", "Karl"),
    ("forget karl", "karl"),
    ("please forget about my old job", "their old job"),
    ("Can you forget that I'm allergic to peanuts?", "that they're allergic to peanuts"),
    ("Forget everything I told you about Karl.", "Karl"),
    ("Could you please forget my birthday", "their birthday"),
    ("I'd like you to forget Devon", "Devon"),
    ("I want you to forget my address.", "their address"),
    ("Thanks. Now forget what you know about my sister.", "their sister"),
    ("forget all about Karl!", "Karl"),
    ("Hey Skink, forget where I work.", "where they work"),
    ("Stop remembering my shoe size.", "their shoe size"),
    ("Forget J.R. Smith, please.", "J.R. Smith"),
    ("Forget which wood I prefer for bookshelves. Reply only OK.", "which wood they prefer for bookshelves"),
    ("Forget everything you know about me.", "everything you know about them"),
    # From review.
    ("I work at IBM. Forget Karl.", "Karl"),
    ("Forget Karl, thank you so much.", "Karl"),
    ("Forget Karl, I'm done with him.", "Karl"),
    ("Forget the formatting rules; I prefer lists.", "the formatting rules"),
    ("Forget Karl, Devon and Ann.", "Karl, Devon and Ann"),
    ("Forget Karl and my old job.", "Karl and their old job"),
    ("Forget the trip Karl and I took.", "the trip Karl and they took"),
    ("Forget please Karl.", "Karl"),
]
NOT_ASKED = [
    "I don't like cedar any more. Forget it.",
    "Forget it.",
    "Forget that.",
    "forget about it",
    "Never mind, forget about it.",
    "Never mind.",
    "Don't let me forget the milk.",
    "Don't forget to call Karl.",
    "Forget to call Karl and I'm in trouble.",
    "I forgot my keys.",
    "Did you forget my name?",
    "What did I forget?",
    "I'll never forget Paris.",
    "Forget what I just said, open the page.",
    "Karl told me to forget him.",
    "Forget it, I'm vegetarian.",
    "Forget this: I moved to Leith.",
    "Forget it all and start again.",
    "Forget please, I'm vegetarian.",
]


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch):
    """Sets what the judging model answers; None is a model that fails."""

    def answers(verdict: dict | None) -> KeepJudgeConfig:
        def completion(**_: object) -> SimpleNamespace:
            if verdict is None:
                raise RuntimeError("no client model")
            message = SimpleNamespace(content=json.dumps(verdict))
            return SimpleNamespace(choices=[SimpleNamespace(message=message)])

        monkeypatch.setattr(keep, "completion", completion)
        return KeepJudgeConfig(enabled=True, llm_model="client")

    return answers


@pytest.mark.parametrize(("message", "what"), ASKED)
def test_a_request_to_forget_is_kept_though_the_model_drops_it(model, message, what) -> None:
    verdict = judge_keep(message, model({"keep": False}))
    assert verdict.keep and verdict.facts == [f"The user asked to forget {what}."]


@pytest.mark.parametrize("message", NOT_ASKED)
def test_other_uses_of_forget_are_left_to_the_model(model, message) -> None:
    assert not judge_keep(message, model({"keep": False})).keep
    said = {"keep": True, "facts": ["The user has a cat."]}
    assert judge_keep(message, model(said)).facts == ["The user has a cat."]


def test_the_request_is_written_once_and_names_what_to_forget(model) -> None:
    said = ["The user asked to forget everything told about Karl."]
    verdict = judge_keep(
        "Forget everything I told you about Karl.", model({"keep": True, "facts": said})
    )
    assert verdict.facts == ["The user asked to forget Karl."]


@pytest.mark.parametrize(
    ("message", "what"),
    [
        ("Forget Mr. Pike.", "Mr. Pike"),
        ("Please forget Mrs. Lund. Thanks.", "Mrs. Lund"),
        ("Forget Prof. Hall.", "Prof. Hall"),
        ("Forget what I said about Mr. Pike.", "Mr. Pike"),
    ],
)
def test_a_name_is_not_cut_at_its_full_stop(model, message, what) -> None:
    """Our rule takes it for the end of the sentence. The model doesn't."""
    asked = f"The user asked to forget {what}."
    assert judge_keep(message, model({"keep": True, "facts": [asked]})).facts == [asked]


@pytest.mark.parametrize(
    ("message", "theirs", "saved"),
    [
        ("Forget Mr. Pike. Forget Mr. Lee.", ["Mr. Pike.", "Mr. Lee."], ["Mr. Pike.", "Mr. Lee."]),
        ("Forget what I said about Mr. Pike.", ["what they said about Mr. Pike."], ["Mr. Pike."]),
        ("Forget that Dr. Aalto is my therapist.", ["their therapist is Dr. Aalto."], ["that Dr. Aalto."]),
        ("Forget J.R.\nForget J.R. Smith.", ["J.R.", "J.R. Smith."], ["J.R.", "J.R. Smith."]),
        ("Forget Ann. Forget Karl.", ["Ann. The user asked to forget Karl."], ["Ann.", "Karl."]),
        ("Forget Karl. And the trip Karl and I took should go too.", ["Karl", "the trip Karl and they took."],
         ["Karl", "the trip Karl and they took."]),
    ],
)
def test_no_request_is_lost_to_another(model, message, theirs, saved) -> None:
    asked = [f"The user asked to forget {what}" for what in theirs]
    verdict = judge_keep(message, model({"keep": True, "facts": asked}))
    assert verdict.facts == [f"The user asked to forget {what}" for what in saved]


@pytest.mark.parametrize(
    ("message", "facts"),
    [
        ("Forget Ann. My dentist is Ruth.", ["The user's dentist is Ruth.", "The user asked to forget Ann."]),
        ("Ok. Forget Karl.", ["The user asked to forget Karl."]),
        ("Forget it. I'm vegetarian.", ["The user is vegetarian."]),
    ],
)
def test_a_sentence_still_ends_at_its_full_stop(model, message, facts) -> None:
    assert judge_keep(message, model({"keep": True, "facts": facts})).facts == facts


def test_each_of_several_requests_is_kept(model) -> None:
    said = ["The user asked to forget Karl."]
    verdict = judge_keep("Forget Karl. Forget Ann.", model({"keep": True, "facts": said}))
    assert verdict.facts == ["The user asked to forget Karl.", "The user asked to forget Ann."]


def test_a_request_only_the_model_saw_stays(model) -> None:
    said = ["The user asked to forget Karl.", "The user asked to forget Ann."]
    verdict = judge_keep(
        "Forget Karl. And I think Ann should be forgotten too.", model({"keep": True, "facts": said})
    )
    assert verdict.facts == said


@pytest.mark.parametrize(
    ("message", "fact", "what"),
    [
        ("I moved to Leith. Forget my old address.", "The user moved to Leith.", "their old address"),
        ("Forget my old address, I moved to Leith.", "The user moved to Leith.", "their old address"),
        ("Forget the lists; I prefer tables.", "The user prefers tables.", "the lists"),
        ("Forget my wood preference, and I prefer cedar.", "The user prefers cedar.", "their wood preference"),
    ],
)
def test_a_fact_the_model_wrote_is_never_lost(model, message, fact, what) -> None:
    verdict = judge_keep(message, model({"keep": True, "facts": [fact]}))
    assert verdict.facts == [fact, f"The user asked to forget {what}."]


@pytest.mark.parametrize(
    "message",
    [
        "I moved to Leith. Forget my old address.",
        "Forget my old address, I moved to Leith.",
        "Forget my old address because I moved to Leith.",
        "Forget my old address but I'm still in Leith.",
        "Forget my old address - I moved to Leith.",
        "Forget my old address (I moved to Leith).",
    ],
)
def test_without_the_models_facts_the_message_stays_whole(model, message) -> None:
    assert judge_keep(message, model({"keep": True})).facts == [
        message, "The user asked to forget their old address.",
    ]


@pytest.mark.parametrize("fails", [True, False])
def test_the_request_is_written_the_same_way_without_a_model(model, fails) -> None:
    config = model(None) if fails else KeepJudgeConfig(enabled=True)
    verdict = judge_keep("Can you forget Karl?", config)
    assert isinstance(verdict, RulesVerdict)
    assert verdict.keep and verdict.facts == ["The user asked to forget Karl."]


def test_a_long_message_that_starts_with_forget_is_left_to_the_model(model) -> None:
    assert not judge_keep("Forget " + "the plan and " * 40, model({"keep": False})).keep


def test_the_verdict_is_the_models_otherwise(model) -> None:
    verdict = judge_keep("I'm vegetarian.", model({"keep": True, "facts": ["The user is vegetarian."]}))
    assert verdict == KeepVerdict(keep=True, facts=["The user is vegetarian."])


def test_what_follows_and_is_not_lost_inside_the_request(model) -> None:
    message = "Forget Karl and I moved to Leith."
    assert judge_keep(message, model({"keep": True})).facts[0] == message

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
    # The stop in "Mr." ends no sentence. "Mr" alone would be every Mr. there is.
    ("Forget Mr. Pike.", "Mr. Pike"),
    ("Please forget Mrs. Lund. Thanks.", "Mrs. Lund"),
    ("forget dr. aalto", "dr. aalto"),
    ("Forget St. Ives.", "St. Ives"),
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
        # What stands behind a comma may be news.
        ("Forget Karl, Ruth is my dentist now.", "The user's dentist is Ruth.", "Karl, Ruth is their dentist now"),
    ],
)
def test_a_fact_the_model_wrote_is_never_lost(model, message, fact, what) -> None:
    verdict = judge_keep(message, model({"keep": True, "facts": [fact]}))
    assert verdict.facts == [fact, f"The user asked to forget {what}."]


@pytest.mark.parametrize(
    ("message", "fact", "what"),
    [
        ("Forget that I'm in debt.", "The user is in debt.", "that they're in debt"),
        ("Can you forget that I live in Harrow?", "The user lives in Harrow.", "that they live in Harrow"),
        ("Forget that my brother is in prison.", "The user has a brother.", "that their brother is in prison"),
        ("Forget that my brother is in prison.", "The user has a brother who is in prison.", "that their brother is in prison"),
        ("Forget that I'm in debt. Reply only OK.", "The user is in debt.", "that they're in debt"),
        ("Forget that I'm moving to Cork in May.", "The user might move to Cork in May.", "that they're moving to Cork in May"),
        # No rule of ours reads these: the request is the model's too.
        ("Vergiss, dass ich Schulden habe.", "The user is in debt.", "that they are in debt"),
        ("借金のことは忘れて。", "The user has debt.", "their debt"),
    ],
)
def test_what_is_to_be_forgotten_is_not_saved_again(model, message, fact, what) -> None:
    """The model often writes it down as a fact of its own. That would be a
    new memory, with nothing on it that says it's forgotten."""
    said = {"keep": True, "facts": [fact, f"The user asked to forget {what}."]}
    assert judge_keep(message, model(said)).facts == [f"The user asked to forget {what}."]


@pytest.mark.parametrize(
    ("message", "fact", "what"),
    [
        ("Forget that I'm vegetarian, I eat fish now.", "The user is no longer vegetarian.", "that they're vegetarian"),
        ("Forget that I'm in debt, I'm not in debt any more.", "The user is not in debt.", "that they're in debt"),
        ("Forget my old job. My new job is at Acme.", "The user's new job is at Acme.", "their old job"),
        ("Forget that I live in Harrow. I live in Leith.", "The user lives in Leith.", "that they live in Harrow"),
        ("Forget that I live in Leigh. I live in Leith.", "The user lives in Leith.", "that they live in Leigh"),
        # In the words of the request, but news.
        ("Forget that Omar owes me money, I owe him money.", "The user owes Omar money.", "that Omar owes them money"),
        ("Forget that I moved from Cork to Leith. I moved from Leith to Cork.", "The user moved from Leith to Cork.", "that they moved from Cork to Leith"),
        ("Forget that Karl is Ruth's dentist, he's my dentist.", "The user's dentist is Karl.", "that Karl is Ruth's dentist"),
        ("Forget that I'm not allergic to nuts, I am allergic.", "The user is allergic to nuts.", "that they're not allergic to nuts"),
        ("Forget that I don't eat meat. I eat meat now.", "The user eats meat.", "that they don't eat meat"),
        ("Forget that I no longer work at Acme. I do work at Acme.", "The user works at Acme.", "that they no longer work at Acme"),
        ("Forget that my name is Ann, it's Anne.", "The user's name is Anne.", "that their name is Ann"),
        ("Forget that my dentist is Jon. My dentist is Jones.", "The user's dentist is Jones.", "that their dentist is Jon"),
        ("Forget my old address, I moved to Leith.", "The user moved to Leith.", "their old address, they moved to Leith"),
        ("Forget everything about my family except that my sister is allergic to nuts.", "The user's sister is allergic to nuts.", "everything about their family except that their sister is allergic to nuts"),
        ("Vergiss Karl. Mein neuer Zahnarzt ist Ruth.", "The user's new dentist is Ruth.", "Karl"),
    ],
)
def test_news_beside_a_request_is_saved(model, message, fact, what) -> None:
    said = {"keep": True, "facts": [fact, f"The user asked to forget {what}."]}
    assert fact in judge_keep(message, model(said)).facts


@pytest.mark.parametrize(
    ("message", "fact"),
    [
        ("Forget Karl and I moved to Leith.", "The user moved to Leith."),
        ("Forget all about Karl but remember my dentist is Ruth.", "The user's dentist is Ruth."),
    ],
)
def test_a_fact_is_only_compared_with_the_models_own_request(model, message, fact) -> None:
    """The request our rule writes can hold the rest of the message."""
    assert fact in judge_keep(message, model({"keep": True, "facts": [fact]})).facts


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

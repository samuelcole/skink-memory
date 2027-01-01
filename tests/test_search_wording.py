"""A question says "my", a saved fact says "The user's". The search reads the fact
the way the person would say it, so that the two meet."""

from __future__ import annotations

import pytest

from skink_memory.backends import build_memory_system
from skink_memory.engine import recall_strategies
from skink_memory.engine.recall_strategies import as_they_would_say_it

# What the app passes on: five memories at most, none under this score.
PASSED, FLOOR = 5, 0.25
# Written before the change, and not used to choose it. All made up.
ASKED = {
    "The user is lactose intolerant.": ("Can I have milk?", "What food upsets my stomach?"),
    "The user is a carpenter.": ("What's my trade?", "What do I do for work?"),
    "The user has a parrot called Captain.": ("What pet do I have?", "What's my bird called?"),
    "The user lives in Leeds.": ("Which town do I live in?", "Where's home for me?"),
    "The user is deaf in one ear.": ("How's my hearing?", "Do I have a disability?"),
    "The user is a widower.": ("Am I married?", "What's my marital status?"),
    "The user plays badminton on Tuesdays.": ("What sport do I play?", "What's my Tuesday activity?"),
    "The user is Muslim.": ("What's my religion?", "What faith do I follow?"),
    "The user drives a delivery van.": ("What's my occupation?", "What do I drive for work?"),
    "The user has asthma.": ("Do I have any medical conditions?", "What's wrong with my lungs?"),
    "The user's son is called Mateo.": ("What's my boy's name?", "Do I have a son?"),
    "The user is retired.": ("Do I still work?", "What's my employment status?"),
    "The user speaks Polish at home.": ("What's my first language?", "Which language does my family use?"),
    "The user is vegetarian.": ("What's my diet?", "Would I eat a steak?"),
    "The user owns an electric car.": ("What kind of vehicle do I own?", "Does my car use gas?"),
    "The user is pregnant.": ("Am I expecting?", "What's my big news?"),
    "The user knits.": ("What's my craft?", "What do I make in my spare time?"),
    "The user is in debt.": ("How are my finances?", "Do I owe money?"),
    "The user is seventeen.": ("How old am I?", "Am I an adult?"),
    "The user is a night owl.": ("Am I a morning person?", "When do I work best?"),
}


def test_everyday_questions_find_the_saved_fact(tmp_path):
    memory = build_memory_system("milamem", storage_dir=tmp_path, llm="none", embedding="st:all-MiniLM-L6-v2")
    for fact in ASKED:
        memory.retain(content=fact, metadata={})
    missed = [
        question
        for fact, questions in ASKED.items()
        for question in questions
        if not any(fact in text and score >= FLOOR for text, score in memory.recall_scored(question, top_k=PASSED))
    ]
    # 26 of 40 were found when the search read the facts as they're saved.
    assert len(missed) <= 5, missed
    # What's returned is still the fact as saved.
    assert "The user has asthma." in memory.recall_scored("What's wrong with my lungs?", top_k=1)[0][0]


def test_the_first_question_after_an_update_embeds_only_itself(tmp_path, monkeypatch):
    embedding = "st:all-MiniLM-L6-v2"
    memory = build_memory_system("milamem", storage_dir=tmp_path, llm="none", embedding=embedding)
    for fact in list(ASKED)[:3]:
        memory.retain(content=fact, metadata={})
    # As a store saved by the version before, which has no vectors for the new wording.
    memory._embedding_cache.clear()
    memory._save_embedding_cache()
    embedded = []
    embed = recall_strategies.embed_texts

    def counted(model, texts):
        embedded.append(list(texts))
        return embed(model, texts)

    monkeypatch.setattr(recall_strategies, "embed_texts", counted)
    memory = build_memory_system("milamem", storage_dir=tmp_path, llm="none", embedding=embedding)
    assert sorted(embedded.pop()) == ["I am a carpenter.", "I am lactose intolerant.", "I have a parrot called Captain."]
    embedded.clear()
    memory.recall_scored("What's my trade?", top_k=5)
    assert embedded == [["What's my trade?"]]


@pytest.mark.parametrize(
    ("saved", "said"),
    [
        ("The user is a pescatarian.", "I am a pescatarian."),
        ("The user's daughter is called Imogen.", "My daughter is called Imogen."),
        ("The user goes to bed at 10.", "I go to bed at 10."),
        ("The user studies law.", "I study law."),
        ("The user was fired in October.", "I was fired in October."),
        ("The user likes their coffee black.", "I like my coffee black."),
        ("The user can't eat gluten.", "I can't eat gluten."),
        ("Imogen lives in Leeds.", "Imogen lives in Leeds."),
        ("Ich wohne in Leeds.", "Ich wohne in Leeds."),
    ],
)
def test_a_fact_is_searched_as_the_person_would_say_it(saved, said):
    assert as_they_would_say_it(saved) == said

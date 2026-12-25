"""Which earlier memories a new one is news about (SKK-455).

At recall, the newest thing the user said about something leads what they said
before. Similar wording can't tell which memories those are: "reading a lot
lately" resembles "getting a lot of exercise lately" as much as "over their
cold" resembles "feeling sick". So the model is asked once, when the memory is
saved, and the answer is kept with it.
"""

from __future__ import annotations

import re
import unicodedata

from pydantic import BaseModel, Field

from . import model_calls, recall_strategies

# On a memory the user typed: ids of the earlier memories it is news about.
NEWS_ABOUT_META_KEY = "skink/news_about"
# Which earlier memories are worth asking about, and how many at once. "Forget
# Julie" and "Julie is going to Tom's party" are only 0.43 alike (SKK-532).
ASK_FLOOR = 0.4
ASK_AT_MOST = 20
# A model is shown an earlier memory only if a sentence the user typed is also
# this much like it, or the new fact very much: the model can be online. Facts
# nearly all start "The user", which makes "The user has a cold" and "The user
# has HIV" 0.6 alike; "I have a cold" isn't. The first is the floor the app gives
# recall. The second is for other languages, which the embedder mostly can't
# match with an English fact, and for memories nobody typed (SKK-566).
TYPED_FLOOR = 0.25
FACT_FLOOR = 0.65
# What a request to forget names, "their dog", against a memory. The whole
# request resembles any "The user has".
NAMED_FLOOR = 0.5
# Not inside an address: scraps of one resemble any "The user has".
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|(?<=[。！？])|\n+")
_SHORTEST_SENTENCE = 5
_MOST_SENTENCES = 200

# Sorting into three lists matters: asked only which notes are about the same
# thing, a small local model says yes to nearly all of them.
SAME_THING_PROMPT = (
    "You get a NEW note about a person and a numbered list of EARLIER notes "
    "about the same person. Sort the numbers of the earlier notes into three "
    "lists, each number in exactly one:\n"
    "- changed: the new note tells you what became of the exact thing in it, "
    "so the earlier note alone would now give an old picture. A new value for "
    "the same thing, an ending, a recovery, even one the user isn't sure of "
    "(\"might\", \"thinks\"), is a change. News about how the "
    "user stands with a person (a break-up, a reunion, a falling-out, a "
    "death, being asked to forget them) changes every earlier note that names "
    "that person, even plain facts about them. Being asked to forget a thing "
    "changes every earlier note about it.\n"
    "- still_true: it's on the same topic, but it stays as true as it was.\n"
    "- something_else: it's about another thing, even if the two are worded "
    "alike.\n"
    "Examples:\n"
    "NEW 'The user sprained their ankle.' EARLIER 'The user plays tennis.' "
    "-> still_true\n"
    "NEW 'The user's ankle has healed.' EARLIER 'The user sprained their "
    "ankle.' -> changed\n"
    "NEW 'The user is planning a weekend in Prague.' EARLIER 'The user is "
    "planning a week in Japan.' -> something_else\n"
    "NEW 'The user wants to bake bread this week.' EARLIER 'The user is "
    "interested in baking.' -> still_true\n"
    "NEW 'The user asked to forget Karl.' EARLIER 'The user plays chess with "
    "Karl.' -> changed\n"
    "NEW 'The user fell out with Karl.' EARLIER 'Karl is a vet.' -> changed"
)


# How the keep judge writes such a request down (`keep.KEEP_SYSTEM_PROMPT`).
_ASKED_TO_FORGET = re.compile(r"The user asked to forget (?:about )?(.+)", re.DOTALL)


def names_who_is_forgotten(new: str, earlier: list[str]) -> list[int]:
    """Positions in `earlier` that name whoever `new` asks to forget.

    The model can miss one, and a plan that names them can be too unlike the
    request for it to be asked (SKK-532). Only a name counts, so one with a
    capital, matched as written: "it" is in too many memories, and "Rose" isn't
    "rose". A hyphen is part of a name: "Ann" isn't "Mary-Ann". Beside another
    word with a capital it can be part of a longer name, which
    `may_name_who_is_forgotten` gives instead."""
    return [position for position, alone in _named(new, earlier) if alone]


def may_name_who_is_forgotten(new: str, earlier: list[str]) -> list[int]:
    """Positions in `earlier` with that name only beside another word with a
    capital: "Ann Smith" may be who `new` means by "Ann", and "Ann Arbor"
    isn't. Only a model can tell (`judge_same_name`)."""
    return [position for position, alone in _named(new, earlier) if not alone]


def _named(new: str, earlier: list[str]) -> list[tuple[int, bool]]:
    request = _ASKED_TO_FORGET.fullmatch(unicodedata.normalize("NFC", new).strip())
    if request is None:
        return []
    # The full stop may end the sentence or belong to the name ("J.R.").
    name = request[1].rstrip(".!").strip()
    if name == name.lower():
        return []
    named = re.compile(rf"(?<![\w-]){re.escape(name)}(?![\w-])")
    found = []
    for position, content in enumerate(earlier):
        content = unicodedata.normalize("NFC", content)
        alone = [not _beside_a_capital(content, match) for match in named.finditer(content)]
        if alone:
            found.append((position, any(alone)))
    return found


def _beside_a_capital(content: str, match: re.Match[str]) -> bool:
    # Not across a full stop: "Ann Arbor. Ann likes tea." has Ann on her own.
    before = re.search(r"(\w)[\w'’-]*\s+$", content[: match.start()])
    after = re.match(r"\s+(\w)", content[match.end() :])
    return any(word is not None and word[1].isupper() for word in (before, after))


SAME_NAME_PROMPT = (
    "The user asked to forget a person or a thing. You get its name, as they "
    "wrote it, and notes that have that name beside other words. Say for each "
    "note what the longer name in it is, and then list the numbers of the "
    "notes in which the name is who or what the user meant.\n"
    "- A person's full name is the same person: 'Karl' and 'Karl Weber', "
    "'Karl' and 'Uncle Karl'.\n"
    "- A town, a company, a book or another thing that only has the name in it "
    "is something else: 'Karl' and 'Karl Marx Avenue', 'Paris' and 'Paris "
    "Hilton'.\n"
    "- The same note can have both. It counts if one of them is meant."
)


class SameNameVerdict(BaseModel):
    longer_names: list[str] = Field(description="For each note, the longer name in it and what it is.")
    same: list[int]


def judge_same_name(llm_model: str, new: str, earlier: list[str]) -> list[int]:
    """Positions in `earlier` whose longer name is who `new` asks to forget.
    Raises when no model answers."""
    listing = "\n".join(f"{number}. {content}" for number, content in enumerate(earlier, 1))
    recall_strategies._ensure_thread_event_loop()
    response = model_calls.completion(
        model=llm_model,
        messages=[
            {"role": "system", "content": SAME_NAME_PROMPT},
            {"role": "user", "content": f"REQUEST: {new}\nNOTES:\n{listing}"},
        ],
        response_format=SameNameVerdict,
        allow_running_loop=True,
    )
    verdict = SameNameVerdict.model_validate_json(response.choices[0].message.content)
    return sorted({n - 1 for n in verdict.same if 1 <= n <= len(earlier)})


def sentences(typed: str) -> list[str]:
    """The message, and each sentence of it: news at the end of a long message
    is lost in the whole. Of very many, the longest ones."""
    parts = dict.fromkeys(part.strip() for part in _SENTENCE_END.split(typed))
    kept = [part for part in parts if len(part) >= _SHORTEST_SENTENCE and part != typed]
    return [typed, *sorted(kept, key=len, reverse=True)[:_MOST_SENTENCES]]


class SameThingVerdict(BaseModel):
    new_is_about: str = Field(description="What the new note is about, in a few words.")
    something_else: list[int]
    still_true: list[int]
    changed: list[int]


def judge_same_thing(llm_model: str, new: str, earlier: list[str]) -> list[int]:
    """Positions in `earlier` that `new` is news about. The isolated model
    call, as `judge_cluster` is; raises when no model answers."""
    listing = "\n".join(f"{number}. {content}" for number, content in enumerate(earlier, 1))
    recall_strategies._ensure_thread_event_loop()
    response = model_calls.completion(
        model=llm_model,
        messages=[
            {"role": "system", "content": SAME_THING_PROMPT},
            {"role": "user", "content": f"NEW: {new}\nEARLIER:\n{listing}"},
        ],
        response_format=SameThingVerdict,
        allow_running_loop=True,
    )
    verdict = SameThingVerdict.model_validate_json(response.choices[0].message.content)
    return sorted({n - 1 for n in verdict.changed if 1 <= n <= len(earlier)})

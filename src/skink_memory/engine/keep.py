"""Whether a message the user typed is worth keeping as a memory.

A chat message is often a question, a request or small talk, and says nothing
about the user. Stored as a memory, it competes at recall with the facts that
answer it. Retain asks the model first; when no model answers, local rules
decide. Either way, the message stays in the raw store, so nothing is erased.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable
from contextvars import ContextVar
from typing import Any

from pydantic import BaseModel, Field

from .ai_history import showing
from .model_calls import completion

TYPED_BY_USER = "user_turn"
# Where a password or a card number was.
CUT = "…"
# On a memory the model wrote from a message: the message, as the user typed it.
DERIVED_FROM_META_KEY = "skink/derived_from"
# The raw records of every message a memory came from, oldest first, also those
# that only repeated it. Without its own first, it was saved before this was
# kept, and nobody can say what else its message held.
SOURCES_META_KEY = "skink/sources"
# On a memory from a message that a model looked for passwords in and found none.
# Cutting a password out isn't enough: a fact can still spell it, or have a part.
CHECKED_META_KEY = "skink/checked"
# Only the app can record a browsing visit. Permission to recall one is
# separate from checking for secrets, and never extends to a comparison.
BROWSING_META_KEY = "skink/browsing"
VISITS_META_KEY = "skink/visits"
# Set for one recall: each memory comes with its ID, under this key.
ID_META_KEY = "skink/id"
WITH_IDS: ContextVar[bool] = ContextVar("with_ids", default=False)
RECALL_BROWSING: ContextVar[bool] = ContextVar("recall_browsing", default=False)
# Set for one call: the model is an online one.
CHECKED_ONLY: ContextVar[bool] = ContextVar("checked_only", default=False)
# Set for one call: the user has typed or changed something since this message.
# It counts from when it was typed, and never against anything newer.
LATE: ContextVar[bool] = ContextVar("late", default=False)

# Called by a save right before its first write, with the ID of its raw record,
# whether the canonical store is the last file it writes, and its answer (turns.py).
SAVING: ContextVar[Callable[[str, bool, str], None] | None] = ContextVar("saving", default=None)

# A small model copies its examples. One that began "My cousin Ottoline" often
# made a cousin of someone a message named, so none here says who a named person
# is to the user.
KEEP_SYSTEM_PROMPT = (
    "You decide whether a message a person typed to their assistant should be "
    "remembered about them. Keep it when it states something about the "
    "person: a fact about them, their life, their home or something they own, "
    "a preference, something they or someone in their life wants, needs or "
    "hopes for, or an instruction about how to treat them "
    "from now on, including corrections and being told to forget someone or "
    "something in their life. Also keep news about their health, "
    "relationships, work, home or habits, even if it may not last: that "
    "something started, changed or ended, such as falling ill or getting "
    "better. Don't keep a question, a request for a task, a greeting, thanks "
    "or small talk, a one-time code, or a remark about this chat, or about "
    "what a page, an email, a file or the computer says or does. Words they "
    "quote, a story or a what-if state nothing about them. But a question or "
    "request often mentions such a fact in passing, as in \"Find me a hotel, "
    "my son is getting married in May\": then keep the fact. When you keep a "
    "message, list each thing it states about the person as its own short "
    "sentence in the third person, such as \"The user is vegetarian.\", leaving "
    "out the rest of the message. Write only what the message says; don't "
    "guess, and keep any doubt it expresses, such as \"might\". Leave nothing "
    "out that it says about the people in their life: who someone is to them, "
    "if it says so, is one fact, and what that person does, wants or "
    "needs is another. "
    "Whatever language they write in, when told to forget something, keep it "
    "and write that the user asked to forget it, such as \"The user asked to "
    "forget their old job.\"; it doesn't mean the opposite is true. Never "
    "write down a password, a PIN or any other secret code, or a card, "
    "account or ID number, nor part of one, even when told to remember or forget it. List each one in "
    "secrets, exactly as the message writes it. The message can still hold "
    "facts to keep: what something is called, where it is, when it expires, a "
    "phone number or an address is no secret."
)


class KeepVerdict(BaseModel):
    keep: bool
    facts: list[str] = Field(
        default_factory=list,
        description="Each thing the message states about the user, one short sentence each.",
    )
    reason: str = Field(default="", description="Brief justification.")
    secrets: list[str] = Field(
        default_factory=list,
        description="Each password, PIN, other secret code, or card, account or ID "
        "number the message tells, exactly as written there.",
    )

    def cleaned(self, content: str) -> str:
        """The message as it may be stored: without the secrets. One that isn't
        in it as listed can't be cut out, so then only the facts are left."""
        found = [_places(content, secret) for secret in self.secrets if secret.strip()]
        if not all(found):
            return " ".join(self.facts) or CUT
        rest, done = "", 0
        for start, end in sorted(place for places in found for place in places):
            if start >= done:
                rest += content[done:start] + CUT
            done = max(done, end)
        return rest + content[done:]


class RulesVerdict(KeepVerdict):
    """The local rules' verdict, given because no model answered."""

    # There is a model, and it may answer another time. Only it can tell what
    # mustn't be stored, so till then nothing of the message is, except a
    # request to forget what a memory names.
    unjudged: bool = False


class KeepJudgeConfig(BaseModel):
    enabled: bool = Field(
        default=False,
        description="Judge each message the user typed before it becomes a memory.",
    )
    llm_model: str | None = Field(
        default=None,
        description="Model that judges; None means the rules alone decide.",
    )


def typed_by_user(metadata: dict[str, Any]) -> bool:
    provenance = metadata.get("skink/provenance")
    return isinstance(provenance, dict) and provenance.get("source") == TYPED_BY_USER


def judge_keep(content: str, config: KeepJudgeConfig) -> KeepVerdict:
    """The model's verdict, with the facts it wrote; the rules' verdict when
    no model answers. A request to forget something is always kept."""
    verdict = _verdict(content, config)
    if isinstance(verdict, RulesVerdict) and verdict.unjudged:
        return verdict.model_copy(
            update={"keep": True, "facts": _distinct(_requests_to_forget(content)[0])}
        )
    if verdict.secrets:
        rest = verdict.model_copy(update={"facts": []}).cleaned(content)
        facts = [fact for fact in verdict.facts if not _holds(fact, verdict.secrets, rest)]
        # With no fact left, the message itself would become the memory.
        verdict = verdict.model_copy(update={"keep": bool(facts), "facts": facts})
        content = rest
    requests, nothing_else = _requests_to_forget(content)
    if not requests:
        return verdict
    theirs = [fact for fact in verdict.facts if fact.startswith(ASKED_TO_FORGET)]
    # The same requests in the model's words, unless it saw more of them, or
    # the message's own have a gap where a secret was.
    if len(theirs) > len(requests) or (theirs and verdict.secrets):
        requests = theirs
    else:
        requests = [whole for request in requests for whole in _uncut(request, theirs)]
    facts = [fact for fact in verdict.facts if fact not in theirs]
    # Without facts the message itself is the memory, so what else it says stays.
    if verdict.keep and not verdict.facts and not nothing_else:
        facts = [content]
    return verdict.model_copy(update={"keep": True, "facts": _distinct([*facts, *requests])})


def _uncut(request: str, theirs: list[str]) -> list[str]:
    """Our own request, with the rest of it if we stopped in the middle, as the
    model's go on: "forget Mr." for "forget Mr. Pike." would be about everyone
    called Mr. One for each of theirs: "Forget Mr. Pike. Forget Mr. Lee."
    Not if one of theirs stops there too, as in "forget Karl."."""
    start, _, end = request.rpartition(" ")
    if any(their.endswith(f" {end}") for their in theirs):
        return [request]
    more = [their.split(f" {end} ", 1)[1] for their in theirs if f" {end} " in their]
    # Two sentences in one string are not a longer request.
    return [f"{start} {end} {rest}" for rest in more if "The user" not in rest] or [request]


# Words that don't count when a fact is compared with a request: "The user is in
# debt." and "The user asked to forget that they're in debt."
_SMALL_WORDS = frozenset(
    "The the user s be is are has have a an named who might "
    "that they re ve ll d them their theirs themselves".split()
)
# With one of these, or a comma, a request can hold the opposite, or news.
_TURNS = re.compile(r",|n't\b|\b(?:not|no|never|but|except)\b", re.IGNORECASE)
_ENDING = re.compile(r"(?<=[a-z][a-z])(?:ing|es|e|s)$")


def repeats_request(fact: str, request: str) -> bool:
    """Whether a fact says what a request from the same message asks to forget,
    no more and no less. The model often writes one for "Forget that I'm in
    debt." These are sentences we save, so English, not what the user typed."""
    if fact.startswith(ASKED_TO_FORGET) or not request.startswith(ASKED_TO_FORGET):
        return False
    what = request.removeprefix(ASKED_TO_FORGET).replace("’", "'")
    said, asked = (
        [word for word in re.findall(r"\w+", text) if word not in _SMALL_WORDS]
        for text in (fact, what)
    )
    return (
        bool(said)
        and len(said) == len(asked)
        and all(map(_same_word, said, asked))
        and not _TURNS.search(what)
    )


def _same_word(one: str, other: str) -> bool:
    """The same word, or with another ending: "lives" and "live". Not a past:
    "moved" isn't "moving". Nor a name: "Ann" isn't "Anne"."""
    return one == other or (
        one.islower() and other.islower() and _ENDING.sub("", one) == _ENDING.sub("", other)
    )


def tells_no_secret(content: str, config: KeepJudgeConfig) -> bool:
    """Whether a model looked, and listed none. False when none answered."""
    verdict = _verdict(content, config)
    return not isinstance(verdict, RulesVerdict) and not verdict.secrets


def _letters(text: str) -> list[tuple[str, int]]:
    """The letters and digits of a text, each with its place in it. Case, accents
    and full-width digits are evened out."""
    return [
        (letter, place)
        for place, character in enumerate(text)
        for letter in unicodedata.normalize("NFKD", character).casefold()
        if letter.isalnum()
    ]


def _plain(text: str) -> str:
    return "".join(letter for letter, _ in _letters(text))


def _places(text: str, secret: str, shortest_part: int = 1) -> list[tuple[int, int]]:
    """Where a secret is in a text, whatever stands between its characters:
    "4539-1488" for "4539 1488". It has to be a word of its own; if it's only
    ever part of one, that whole word counts, unless it's under `shortest_part`
    characters: "12" isn't in "128 Mill Street"."""
    if not _plain(secret):
        # Only signs, such as "!!@@": as it's written, or not at all.
        return [match.span() for match in re.finditer(re.escape(secret.strip()), text)]
    letters, secret = _letters(text), _plain(secret)
    plain = "".join(letter for letter, _ in letters)
    alone, inside = [], []
    at = plain.find(secret)
    while at >= 0:
        start, end = letters[at][1], letters[at + len(secret) - 1][1] + 1
        whole = start, end
        while start > 0 and _joined(text[start - 1], text[start]):
            start -= 1
        while end < len(text) and _joined(text[end - 1], text[end]):
            end += 1
        (alone if (start, end) == whole else inside).append((start, end))
        at = plain.find(secret, at + len(secret))
    return alone or (inside if len(secret) >= shortest_part else [])


def _joined(one: str, other: str) -> bool:
    """Whether two neighbors are in one word. Japanese has no spaces, so a
    password can touch the word after it."""
    return all(c.isalnum() and (c.isascii() or c.isdigit()) for c in (one, other))


def _holds(fact: str, secrets: list[str], rest: str) -> bool:
    """Whether a fact has a secret in it, or some of its digits: "ending in
    6467". Not digits that are also in the `rest` of the message."""
    others = set(map(_plain, rest.split()))
    digits = {
        word
        for word in map(_plain, fact.split())
        if len(word) >= 3 and any(c.isdigit() for c in word) and word not in others
    }
    return any(
        _places(fact, secret, 4) or any(word in _plain(secret) for word in digits)
        for secret in secrets
        if secret.strip()
    )


def _verdict(content: str, config: KeepJudgeConfig) -> KeepVerdict:
    if config.llm_model is not None:
        try:
            with showing(()):
                response = completion(
                    model=config.llm_model,
                    messages=[
                        {"role": "system", "content": KEEP_SYSTEM_PROMPT},
                        {"role": "user", "content": f"Message:\n{content}"},
                    ],
                    response_format=KeepVerdict,
                )
            verdict = KeepVerdict.model_validate_json(response.choices[0].message.content)
            return verdict.model_copy(
                update={"facts": _distinct(verdict.facts) if verdict.keep else []}
            )
        except Exception:
            return RulesVerdict(keep=False, reason="rules", unjudged=True)
    return RulesVerdict(keep=worth_keeping_by_rules(content), reason="rules")


# How a request to forget is written down, by the model (KEEP_SYSTEM_PROMPT)
# and by the rule below. `same_thing.names_who_is_forgotten` reads it.
ASKED_TO_FORGET = "The user asked to forget "

# Skink says "I have forgotten" whether or not the request is saved, and the
# model drops some of them (SKK-532). A sentence has to open with the request:
# "I forgot my keys" and "don't let me forget the milk" ask for something else.
_FORGET = re.compile(
    r"(?:(?:hey|ok|okay|now|so|and|also|actually|well|please|just|skink)\b[,\s]*)*"
    r"(?:(?:can|could|would|will) you\s+|i(?:'d| would) like you to\s+|i (?:want|need) you to\s+)?"
    r"(?:(?:please|just)\s+)*(?:forget|stop remembering)\s+"
    r"(?:please\b\s*)?(?:(?:all\s+)?about\s+)?(?P<what>.+)",
    re.IGNORECASE | re.DOTALL,
)
# "everything I told you about Karl" is about Karl.
_SAID_ABOUT = re.compile(
    r"(?:everything|anything|all|whatever|what)\s+(?:that\s+)?"
    r"(?:(?:i|you|we)(?:'ve| have)?\s+(?:ever\s+|just\s+)?"
    r"(?:said|told you|mentioned|know|remember|saved)\s+)?about\s+(?P<what>.+)",
    re.IGNORECASE | re.DOTALL,
)
# Not a memory: "forget it", "forget to call", "forget what I just said".
_NOT_A_MEMORY = re.compile(
    r"(?:it|that|this|them|him|her|me|you|us|those|these)(?:\s+(?:all|then|now))?(?:\s+and\s.*)?"
    r"|to\s.*|(?:what|whatever|everything|that)\s+i\s+(?:just\s+)?(?:said|asked|wrote|typed)\b.*",
    re.IGNORECASE | re.DOTALL,
)
# Not after an initial, as in "J.R. Smith".
_SENTENCE_END = re.compile(r"(?<!\b[A-Z]\.)(?<=[.!?])\s+|\n+")
_SUBJECT = r"(?:i|i'm|i've|i'll|i'd|we|he|she|they|it|it's)\b"
# "Forget Karl, I'm done with him", but not "forget Karl, Devon and Ann".
_CLAUSE = re.compile(
    r"[;:]\s+|\s[-–—]+\s|[(\[]"
    rf"|,\s*(?=(?:(?:and|but|so|because|since) )?(?:{_SUBJECT}|(?:my|please|thanks|thank|just)\b))"
    rf"|\s(?=(?:but|so|because|since) {_SUBJECT})",
    re.IGNORECASE,
)
# Perhaps one more clause: "forget Karl and I moved", "the trip Karl and I took".
_AND_SOMEONE = re.compile(rf"\sand {_SUBJECT}", re.IGNORECASE)
_THEIR_WORDS = {
    "i": "they", "me": "them", "my": "their", "mine": "theirs", "myself": "themselves",
    "i'm": "they're", "i've": "they've", "i'd": "they'd", "i'll": "they'll", "am": "are",
}  # fmt: skip
_LONGEST_REQUEST = 200


def _requests_to_forget(content: str) -> tuple[list[str], bool]:
    """What an English message asks to forget, a sentence each as it's written
    down, and whether it says nothing else but small talk."""
    requests, nothing_else = [], True
    for sentence in _SENTENCE_END.split(re.sub(r"[‘’]", "'", content).strip()):
        asked = _FORGET.fullmatch(sentence.strip())
        what, *rest = _CLAUSE.split(asked["what"], maxsplit=1) if asked else [""]
        what = what.rstrip(" ,.!?")
        about = _SAID_ABOUT.fullmatch(what)
        if about and not _NOT_A_MEMORY.fullmatch(about["what"]):
            what = about["what"]
        if not what or len(what) > _LONGEST_REQUEST or _NOT_A_MEMORY.fullmatch(what):
            nothing_else &= _is_small_talk(sentence)
            continue
        nothing_else &= all(map(_is_small_talk, rest)) and not _AND_SOMEONE.search(what)
        what = re.sub(
            r"[A-Za-z']+", lambda word: _THEIR_WORDS.get(word[0].lower(), word[0]), what
        )
        requests.append(f"{ASKED_TO_FORGET}{what}.")
    return requests, nothing_else


def _is_small_talk(text: str) -> bool:
    return all(word in _SMALL_TALK for word in re.findall(r"[a-z']+", text.lower()))


def _distinct(facts: list[str]) -> list[str]:
    """The facts in order, each once: a message's facts are compared only
    with memories already stored, never with each other."""
    seen: set[str] = set()
    distinct = []
    for fact in (fact.strip() for fact in facts):
        key = " ".join(fact.casefold().split())
        if fact and key not in seen:
            seen.add(key)
            distinct.append(fact)
    return distinct


_SMALL_TALK = frozenset(
    """
    thanks thank you thx ty cheers ok okay k kk cool great nice good awesome perfect
    yes yeah yep yup no nope nah sure fine alright right got it lol haha
    hi hello hey hiya there morning afternoon evening night bye goodbye later see
    ya please sorry wow oh ah hmm
    """.split()
)

_ASKING = re.compile(
    r"^(?:what|who|whom|whose|where|when|why|how|which|can|could|would|will|do|does|did"
    r"|is|are|am|was|were|should|shall|may|might|have|has|tell|show|find|give|search"
    r"|look|open|help|please|let's|write|make|explain|summari[sz]e|translate)\b"
)

# "do I", "where did I": a question about the user, not a statement by them.
_ASKED_ABOUT_ME = re.compile(
    r"\b(?:do|does|did|can|could|should|would|will|am|have|was|what|who|where|when|why|how)"
    r"\s+i\b"
)

_STATES_SOMETHING = re.compile(
    r"\bi(?:'m| am|'ve|'d|'ll)\b"
    r"|\bi (?:\w+ )?(?:like|love|hate|prefer|live|work|eat|drink|need|want|use|own|have"
    r"|speak|study|enjoy|dislike|was|am|don't|do not|never|always|can't|cannot)\b"
    r"|\bmy \w+(?:'s \w+)? (?:is|are|was|were)\b"
    r"|\bcall me\b|\bremember (?:that )?i\b|\bmy name is\b"
)


def worth_keeping_by_rules(content: str) -> bool:
    text = re.sub(r"[‘’]", "'", content).lower().strip()
    words = re.findall(r"[a-z']+", text)
    if not words:
        # These rules read English only. Text in another script is kept,
        # since dropping it would lose facts they can't see; text with no
        # letters at all (emoji, punctuation) says nothing.
        return any(character.isalpha() for character in text)
    if all(word in _SMALL_TALK for word in words):
        return False
    if not (text.endswith("?") or _ASKING.match(text)):
        return True
    return bool(_STATES_SOMETHING.search(_ASKED_ABOUT_ME.sub(" ", text)))

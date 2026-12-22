"""Whether a message the user typed is worth keeping as a memory.

A chat message is often a question, a request or small talk, and says nothing
about the user. Stored as a memory, it competes at recall with the facts that
answer it. Retain asks the model first; when no model answers, local rules
decide. Either way, the message stays in the raw store, so nothing is erased.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field

from .model_calls import completion

TYPED_BY_USER = "user_turn"
# On a memory the model wrote from a message: the message, as the user typed it.
DERIVED_FROM_META_KEY = "skink/derived_from"
# The reason on a verdict the local rules gave because no model answered.
JUDGED_BY_RULES = "rules"

KEEP_SYSTEM_PROMPT = (
    "You decide whether a message a person typed to their assistant should be "
    "remembered about them. Keep it when it states something about the "
    "person: a fact about them or their life, a password, code or ID number "
    "they tell you, a preference, or an instruction about how to treat them "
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
    "guess, and keep any doubt it expresses, such as \"might\". When told to "
    "forget something, write that the user asked to forget it, such as \"The "
    "user asked to forget their old job.\"; it doesn't mean the opposite is "
    "true."
)


class KeepVerdict(BaseModel):
    keep: bool
    facts: list[str] = Field(
        default_factory=list,
        description="Each thing the message states about the user, one short sentence each.",
    )
    reason: str = Field(default="", description="Brief justification.")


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
    """The model's verdict, with the facts it wrote; the rules' verdict,
    with none, when no model answers."""
    if config.llm_model is not None:
        try:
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
            pass
    return KeepVerdict(keep=worth_keeping_by_rules(content), reason=JUDGED_BY_RULES)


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

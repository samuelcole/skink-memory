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

KEEP_SYSTEM_PROMPT = (
    "You decide whether a message a person typed to their assistant should be "
    "remembered about them. Keep it when it states something about the person: "
    "a fact about them or their life, a preference, or an instruction about how "
    "to treat them from now on, including corrections. Don't keep a question, a "
    "request for a task, a greeting, thanks or small talk, unless it also states "
    "such a fact."
)


class KeepVerdict(BaseModel):
    keep: bool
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


def worth_keeping(content: str, config: KeepJudgeConfig) -> bool:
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
            return KeepVerdict.model_validate_json(response.choices[0].message.content).keep
        except Exception:
            pass
    return worth_keeping_by_rules(content)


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

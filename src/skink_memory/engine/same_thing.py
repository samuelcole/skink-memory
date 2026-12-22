"""Which earlier memories a new one is news about (SKK-455).

At recall, the newest thing the user said about something leads what they said
before. Similar wording can't tell which memories those are: "reading a lot
lately" resembles "getting a lot of exercise lately" as much as "over their
cold" resembles "feeling sick". So the model is asked once, when the memory is
saved, and the answer is kept with it.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from . import model_calls, recall_strategies

# On a memory the user typed: ids of the earlier memories it is news about.
NEWS_ABOUT_META_KEY = "skink/news_about"
# Which earlier memories are worth asking about, and how many at once.
ASK_FLOOR = 0.5
ASK_AT_MOST = 20

SAME_THING_PROMPT = (
    "You get a NEW note about a person and a numbered list of EARLIER notes "
    "about the same person. For each earlier note, decide whether the new "
    "note is news about the exact thing in it: the same illness, person, "
    "home, commute, job, habit, plan or object. A new value for the same "
    "thing counts (they moved home, their commute changed, they feel "
    "better). Asking to forget someone or something counts as news about "
    "every earlier note on that person or thing. Similar wording or a shared "
    "general topic does not count: two different trips, hobbies, purchases "
    "or people are different things."
)


class SameThingVerdict(BaseModel):
    new_is_about: str = Field(default="", description="What the new note is about.")
    same_thing: list[int] = Field(
        description="Numbers of the earlier notes it is news about, or empty."
    )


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
    return sorted({n - 1 for n in verdict.same_thing if 1 <= n <= len(earlier)})

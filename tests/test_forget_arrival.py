"""What a person said last about a memory counts, whatever order it arrives in.

Each case is run twice: with what comes late marked as late, and without, as
from another chat that can't know. Needs only fixtures main already has."""

import pytest
from test_forget_on_request import (  # noqa: F401
    BANK, DEBT, FORGET_DEBT, FORGET_JOB, FORGET_JULIE, JOB, PARTY, SISTER, late, memory,
)

FORGET = "Forget that I'm in debt."
OTHER_WORDS = "The user asked to forget their search for work."
BOTH = "Julie's off to Tom's do. My sister lives in Porto."
marks = pytest.mark.parametrize("marked", [False, True], ids=["unmarked", "marked"])


@pytest.fixture
def say(late):
    """Says each message on its day. One older than what came before is late."""
    days = [0]

    def arrive(marked, *messages):
        for day, message, facts in messages:
            late(day, message, facts, is_late=marked and day < max(days))
            days.append(day)

    return arrive


@marks
def test_a_newer_forget_in_other_words(memory, say, marked):
    memory.about[OTHER_WORDS] = {JOB}
    say(marked, (1, JOB, [JOB]), (2, "Forget my search for work.", [OTHER_WORDS]),
        (4, "Forget my job search.", [FORGET_JOB]), (3, JOB, [JOB]))
    assert memory.recalled()[JOB] is True


def test_unrelated_later_forget_delays_restoration(memory, say):
    # The model cannot be shown a hidden fact to rule out a paraphrase.
    say(False, (1, JOB, [JOB]), (1, PARTY, [PARTY]),
        (2, "Forget my job search.", [FORGET_JOB]),
        (4, "Forget Julie.", [FORGET_JULIE]),
        (3, JOB, [JOB]))
    assert memory.recalled()[PARTY] is True
    assert memory.recalled()[JOB] is True
    say(False, (5, JOB, [JOB]))
    assert memory.recalled()[JOB] is False
    assert memory.recalled()[PARTY] is True


@marks
def test_an_older_forget_after_it_was_said_again(memory, say, marked):
    say(marked, (1, PARTY, [PARTY]), (2, "Forget Julie.", [FORGET_JULIE]), (4, PARTY, [PARTY]))
    assert memory.recalled()[PARTY] is False
    say(marked, (3, "Forget Julie, please.", [FORGET_JULIE]))
    assert memory.recalled()[PARTY] is False


@marks
def test_an_older_forget_after_a_message_with_more_was_said_again(memory, say, marked):
    """The model writes down only the other fact the second time."""
    say(marked, (1, BOTH, [PARTY, SISTER]), (2, "Forget Julie.", [FORGET_JULIE]), (4, BOTH, [SISTER]))
    assert memory.recalled()[PARTY] is False
    say(marked, (3, "Forget Julie, please.", [FORGET_JULIE]))
    assert memory.recalled()[PARTY] is False


@marks
def test_older_forget_that_also_states_the_fact(memory, say, marked):
    memory.about[FORGET_DEBT] = {DEBT}
    say(marked, (1, DEBT, [DEBT]), (2, FORGET, [FORGET_DEBT]), (4, DEBT, [DEBT]))
    assert memory.recalled()[DEBT] is False
    say(marked, (3, FORGET, [DEBT, FORGET_DEBT]))
    assert memory.recalled()[DEBT] is False


@marks
@pytest.mark.parametrize("order", [(2, 3), (3, 2)], ids=["debt-first", "forget-first"])
def test_a_repeated_forget_and_what_was_said_between(memory, say, marked, order):
    """The first request stated the debt too, so the two were saved together."""
    memory.about[FORGET_DEBT] = {DEBT}
    between = {2: (2, "I'm in debt.", [DEBT]), 3: (3, FORGET, [FORGET_DEBT])}
    say(marked, (1, FORGET, [DEBT, FORGET_DEBT]), (4, "I have an interview.", [BANK]))
    say(marked, *(between[day] for day in order))
    assert memory.recalled()[DEBT] is True


@pytest.mark.parametrize("day, hidden", [(3, True), (5, False)])
def test_control_said_after_every_forget_it_comes_back(memory, say, day, hidden):
    """In order. A fix mustn't simply hide more."""
    say(False, (1, PARTY, [PARTY]), (4 if hidden else 3, "Forget Julie.", [FORGET_JULIE]))
    if not hidden:
        say(False, (day, PARTY, [PARTY]))
    assert memory.recalled()[PARTY] is hidden

"""Filled pauses are taken out of a heard line; words that look like them, and backchannels, stay.

“Uh”, “um”, “er” and the like hold the turn and mean nothing, so an application reads the line without
them. A line of nothing but hesitation becomes empty. Backchannels (“uh-huh”, “mm-hmm”) and discourse
markers (“okay”, “so”) are words and stay.
"""

import pytest

from speech_basis.hearing.fillers import without_filled_pauses


@pytest.mark.parametrize(
    "heard, line",
    [
        ("Uh let's take a look at the last story.", "Let's take a look at the last story."),
        ("Let's take a look at uh the last story.", "Let's take a look at the last story."),
        ("Okay, uh, stop.", "Okay, stop."),
        ("Er, um, next story please", "Next story please"),
        ("Mm. Okay.", "Okay."),
        ("Story five, um.", "Story five."),
        ("What? Um.", "What?"),
        ("Hmm... I think so.", "I think so."),
        ("uh tell me about the measles story", "tell me about the measles story"),
        ("Uh.", ""),
        ("Hmm.", ""),
        ("Um, uh...", ""),
    ],
)
def test_filled_pauses_are_taken_out(heard, line):
    assert without_filled_pauses(heard) == line


@pytest.mark.parametrize(
    "heard",
    [
        "Uh-huh.",
        "Mm-hmm, go on.",
        "Uh-uh.",
        "Mm hmm.",
        "Uh huh, yes.",
        "The umpire made a call.",
        "Ahmed called.",
        "Error rates are high.",
        "So, what's next?",
        "",
    ],
)
def test_words_that_look_like_pauses_stay(heard):
    assert without_filled_pauses(heard) == heard

"""The wake word: a line is addressed when it begins with the name, and the rest is the prompt."""

import pytest

from speech_basis.hearing.hearing import Hearing
from speech_basis.hearing.wake import WakeWord
from tests.test_hearing import FakeMicrophone, FakeVAD, Lines, silence, tone

JUNIPER = WakeWord("Juniper")


@pytest.mark.parametrize(
    "text, prompt",
    [
        ("Juniper, what time is it?", "what time is it?"),
        ("Hey Juniper! Turn on the lights", "Turn on the lights"),
        ("Okay, Junipur, tell me a story.", "tell me a story."),  # a near spelling
        ("juniper's turn", "turn"),
        ("Juniper: dance", "dance"),
        ("Juniper.", ""),
        ("Juniper", ""),
        ("Juniper?", ""),
        ("So Juniper, look outside.", "look outside."),
        ("Hey there Juniper, be quiet.", "be quiet."),
        ("Oh, hey, Juniper.", ""),
        ("Woo-hoo! Juniper, dance.", "dance."),  # a sentence before the name: often a sound in the room
        ("Thank you. Juniper, sing!", "sing!"),
        ("“Juniper,” sing", "sing"),
        ("Okay, so, hey, Juniper, dance.", "dance."),  # the fourth word: the last place it may be
    ],
)
def test_a_line_that_begins_with_the_name_is_addressed(text, prompt):
    assert JUNIPER.prompt(text) == prompt


@pytest.mark.parametrize(
    "text",
    [
        "Thank you.",
        "I told Juniper to dance",  # words that run into the name
        "So I told Juniper to dance.",
        "Where is Juniper?",
        "Hello there, my friend Juniper.",
        "Okay, so, well, hey, Juniper, dance.",  # the fifth word: too late
        "Jupiter is bright tonight",  # sounds alike, but not alike enough
        "Junipers grow here",  # alike, but it does not end as the name does
        "",
        "  ",
    ],
)
def test_other_lines_are_not_addressed(text):
    assert JUNIPER.prompt(text) is None


def test_the_spellings_a_model_uses_count_as_the_name():
    juniper = WakeWord("Juniper", spellings=["Jennifer", "Juni per"])
    assert juniper.prompt("Jennifer, stop.") == "stop."
    assert juniper.prompt("Hey Juni per, what's next?") == "what's next?"  # written as two words


def test_a_vowel_sound_may_end_a_near_spelling():
    assert WakeWord("Rosemary").prompt("Rosemarie, stop.") == "stop."
    assert WakeWord("Rosemary").prompt("Rosemarks, stop.") is None


async def hear(asr: Lines, wake_required: bool = False, wait_for_rest_ms: int = 0) -> list:
    audio = silence(0.2) + tone(0.4) + silence(0.5) + tone(0.4) + silence(0.5)
    hearing = Hearing(FakeMicrophone(audio), FakeVAD(), asr, wait_for_rest_ms=wait_for_rest_ms, wake=JUNIPER)
    hearing.wake_required = wake_required
    async with hearing:
        return [heard async for heard in hearing]


async def test_each_line_says_whether_it_was_addressed_and_none_is_dropped():
    heard = await hear(Lines("Um, uh, so, well, Juniper, dance.", "What a day."))
    assert [(line.addressed, line.prompt) for line in heard] == [(True, "dance."), (False, None)]
    assert heard[0].text == "So, well, Juniper, dance."  # the name is looked for in the cleaned line


async def test_without_a_wake_word_lines_say_nothing_about_it():
    audio = silence(0.2) + tone(0.4) + silence(0.5)
    async with Hearing(FakeMicrophone(audio), FakeVAD(), Lines("Juniper, dance.")) as hearing:
        (line,) = [heard async for heard in hearing]
    assert (line.addressed, line.prompt) == (None, None)


async def test_while_the_name_is_required_an_unaddressed_line_does_not_wait_for_the_rest():
    asr = Lines("I was going to", "Juniper, what time is it?")
    heard = await hear(asr, wake_required=True, wait_for_rest_ms=800)
    assert [(line.text, line.prompt) for line in heard] == [
        ("I was going to", None),
        ("Juniper, what time is it?", "what time is it?"),
    ]


async def test_an_addressed_unfinished_line_still_waits_for_the_rest():
    asr = Lines("Juniper, turn on the", "Juniper, turn on the lights.")
    (line,) = await hear(asr, wake_required=True, wait_for_rest_ms=800)
    assert line.joined and line.prompt == "turn on the lights."


def test_the_naming_tool_finds_how_the_name_was_written():
    from tools.wake_names import spread, written_as

    assert written_as("Hey {}, what time is it?", "Xyla", "Hey Sila, what time is it?") == "sila"
    assert written_as("{}.", "Kaito", "Cato.") == "cato"
    assert written_as("Hey {}, what time is it?", "Xyla", "A different line.") is None
    from speech_basis.speaking.voices import Voice

    us, gb = ("American", "female"), ("British", "male")
    kinds = [("A", *us), ("B", *us), ("C", *gb), ("D", *gb), ("Pirate", "", "")]
    voices = [Voice(name, name, accent, gender) for name, accent, gender in kinds]
    assert spread(voices, 4) == ["A", "C", "Pirate", "B"]

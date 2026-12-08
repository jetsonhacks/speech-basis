"""An application's own sounds in what is said: one before the words, one in a gap while the text is awaited,
and silence for a pause; each followed, not cut, by what comes after."""

import asyncio
import time

import numpy as np
import pytest

from speech_basis.speaking.speaker import PipeWireSpeaker, silence
from speech_basis.speaking.speaking import Speaking

WORDS, CHIME, PULSE = 100, 1000, 2000  # the levels of each, to tell them apart in what was played


def tone(level: int, seconds: float) -> bytes:
    return np.full(round(seconds * 24000), level, "<i2").tobytes()


class WordsTTS:
    """Each sentence's audio is 0.2 s at the level of words, made ``delay`` seconds after it is asked for."""

    def __init__(self, delay: float = 0.0) -> None:
        self.delay, self.asked = delay, {}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        pass

    async def stream(self, text: str):
        self.asked[text] = time.monotonic()
        await asyncio.sleep(self.delay)
        yield tone(WORDS, 0.2)


def file_speaker(path) -> PipeWireSpeaker:
    return PipeWireSpeaker(command=["sh", "-c", f"cat > {path}"])


def runs(path) -> list[tuple[int, float]]:
    """What was played, as runs of one level: (level, seconds)."""
    samples = np.fromfile(path, "<i2")
    edges = np.flatnonzero(np.diff(samples)) + 1
    starts, ends = np.r_[0, edges], np.r_[edges, samples.size]
    return [(int(samples[a]), round((b - a) / 24000, 3)) for a, b in zip(starts, ends, strict=True)]


async def arriving(*pieces: str, gap: float):
    for index, piece in enumerate(pieces):
        if index:
            await asyncio.sleep(gap)
        yield piece


async def test_a_sound_before_the_words_is_not_cut_by_them_and_the_words_are_made_while_it_plays(tmp_path):
    tts = WordsTTS()
    async with Speaking(file_speaker(tmp_path / "out"), tts, normalize=None) as talk:
        started = time.monotonic()
        await talk.sound(tone(CHIME, 0.6))
        returned = time.monotonic() - started
        spoken = await talk.say("Hello.")
    assert runs(tmp_path / "out") == [(CHIME, 0.6), (WORDS, 0.2)]
    assert returned < 0.1  # once it had begun
    assert tts.asked["Hello."] - started < 0.2  # made while the chime played, not after
    assert spoken.sentences[0].starts_at == pytest.approx(0.6)


async def test_a_sound_in_a_gap_is_refused_while_words_are_made_written_or_still_to_be_heard(tmp_path):
    async with Speaking(file_speaker(tmp_path / "out"), WordsTTS(delay=0.15), normalize=None) as talk:
        nothing_said = await talk.sound_in_gap(tone(PULSE, 0.1))
        saying = asyncio.create_task(talk.say(arriving("One. ", "Two.", gap=0.8)))
        await asyncio.sleep(0.05)
        made = await talk.sound_in_gap(tone(PULSE, 0.1))  # "One." is being made
        await asyncio.sleep(0.2)
        unheard = await talk.sound_in_gap(tone(PULSE, 0.1))  # written at 0.15 s, heard out at 0.35 s
        await asyncio.sleep(0.25)
        gap = await talk.sound_in_gap(tone(PULSE, 0.5))  # heard out, and "Two." awaited until 0.8 s
        spoken = await saying
    assert (nothing_said, made, unheard, gap) == (False, False, False, True)
    assert runs(tmp_path / "out") == [(WORDS, 0.2), (PULSE, 0.5), (WORDS, 0.2)]  # "Two." after, not over it
    assert not spoken.interrupted and spoken.text == "One. Two."


async def test_an_interruption_silences_a_sound_in_the_gap_too(tmp_path):
    speaker = file_speaker(tmp_path / "out")
    async with Speaking(speaker, WordsTTS(), normalize=None) as talk:
        saying = asyncio.create_task(talk.say(arriving("One. ", "Two.", gap=2.0)))
        await asyncio.sleep(0.3)
        began = time.monotonic()
        assert await talk.sound_in_gap(tone(PULSE, 2.0))
        returned = time.monotonic() - began
        await asyncio.sleep(0.2)
        talk.interrupt()
        spoken = await saying
    assert spoken.interrupted and returned < 0.05  # it returned as the sound began, at once
    assert runs(tmp_path / "out")[1][1] < 1.0  # the rest of the pulse was never written


async def test_silence_said_as_a_pause_is_that_long(tmp_path):
    speaker = file_speaker(tmp_path / "out")
    async with Speaking(speaker, WordsTTS(), normalize=None) as talk:
        started = time.monotonic()
        async with talk.stretch():
            await talk.say("One.")
            await talk.sound(silence(0.5))
            two = await talk.say("Two.")
        took = time.monotonic() - started
    assert runs(tmp_path / "out") == [(WORDS, 0.2), (0, 0.5), (WORDS, 0.2)]
    assert two.sentences[0].starts_at == pytest.approx(0.7)
    assert 0.89 <= took < 1.1 and speaker.underruns == 0

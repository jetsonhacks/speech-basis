"""Hearing: utterances become clean lines; an unfinished line waits for the rest, and the two are heard as
one.

The microphone plays a script of tone and silence in real time, the VAD hears loudness, and the speech server
answers with scripted lines.
"""

import asyncio
import math
from array import array

import numpy as np
import pytest

from speech_basis.hearing.asr import Transcript
from speech_basis.hearing.hearing import Hearing
from speech_basis.hearing.unfinished import joined, sounds_finished
from speech_basis.hearing.vad import SAMPLE_RATE, WINDOW, SileroProfile, SileroSegmenter, Utterance

CHUNK = 2 * WINDOW  # bytes: one window at a time, as the microphone hands them on


def tone(seconds: float) -> bytes:
    n = round(seconds * SAMPLE_RATE)
    return array("h", (int(3000 * math.sin(2 * math.pi * 220 * i / SAMPLE_RATE)) for i in range(n))).tobytes()


def silence(seconds: float) -> bytes:
    return bytes(2 * round(seconds * SAMPLE_RATE))


class Loudness:
    def __call__(self, window):
        return 0.9 if float(np.sqrt(np.mean(window**2))) > 0.02 else 0.05


class FakeVAD:
    def segmenter(self):
        return SileroSegmenter(Loudness(), SileroProfile(end_silence_ms=300, pre_roll_ms=100))


class FakeMicrophone:
    """``audio`` in real time, a window at a time; then the recording ends."""

    def __init__(self, audio: bytes) -> None:
        self.audio, self.at = audio, 0

    async def open(self):
        pass

    async def close(self):
        pass

    async def read(self) -> bytes:
        await asyncio.sleep(WINDOW / SAMPLE_RATE)
        piece, self.at = self.audio[self.at : self.at + CHUNK], self.at + CHUNK
        return piece


class Lines:
    """Hears each utterance as the next line given; keeps what it was sent."""

    def __init__(self, *texts: str) -> None:
        self.texts, self.heard = list(texts), []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        pass

    async def transcribe(self, pcm: bytes) -> Transcript:
        self.heard.append(pcm)
        return Transcript(self.texts.pop(0), 1.0)


async def lines(audio: bytes, asr: Lines, wait_for_rest_ms: int = 0) -> list:
    async with Hearing(FakeMicrophone(audio), FakeVAD(), asr, wait_for_rest_ms=wait_for_rest_ms) as hearing:
        return [heard async for heard in hearing]


@pytest.mark.parametrize(
    ("text", "finished"),
    [
        ("What a day.", True),
        ("Where was Virgil Earp?", True),
        ("Stop!", True),
        ("“Hello.”", True),
        ("", True),
        ("Tell me how much", False),
        ("Tell me about...", False),
        ("Tell me about…", False),
        ("So we talk about,", False),
    ],
)
def test_a_line_sounds_finished_when_it_ends_as_a_sentence(text, finished):
    assert sounds_finished(text) is finished


def test_joined_audio_takes_the_overlap_once():
    first = Utterance(1, bytes(2 * (45120 - 16000)), 16000, 20800, 40000, 45120, 19200, 0.9)
    rest = Utterance(2, bytes(2 * (75120 - 44000)), 44000, 48800, 70000, 75120, 21200, 0.95)
    line = joined(first, rest)  # the second's pre-roll repeats the last 1,120 samples of the first's silence
    assert len(line.pcm) == 2 * ((45120 - 16000) + (75120 - 44000) - 1120)
    assert (line.start, line.onset, line.last_speech, line.end) == (16000, 20800, 70000, 75120)


async def test_each_utterance_becomes_a_clean_line():
    audio = silence(0.2) + tone(0.4) + silence(0.5) + tone(0.4) + silence(0.5)
    heard = await lines(audio, Lines("Uh, what time is it?", "Okay, um, thanks."))
    assert [(line.raw, line.text) for line in heard] == [
        ("Uh, what time is it?", "What time is it?"),
        ("Okay, um, thanks.", "Okay, thanks."),
    ]
    first = heard[0]
    assert 0.2 < first.speech_ended_at - first.speech_began_at < 0.5
    assert 0.3 <= first.hearing_seconds < 0.6  # the 300 ms end silence, then recognition


async def test_a_line_that_is_only_hesitation_is_not_a_line():
    audio = silence(0.2) + tone(0.4) + silence(0.5) + tone(0.4) + silence(0.5)
    assert [line.text for line in await lines(audio, Lines("Um, uh...", "Hello."))] == ["Hello."]


async def test_with_waiting_off_an_unfinished_line_is_not_joined():
    audio = silence(0.2) + tone(0.4) + silence(0.5) + tone(0.4) + silence(0.5)
    heard = await lines(audio, Lines("Tell me how much", "memory there is."), wait_for_rest_ms=0)
    assert [line.text for line in heard] == ["Tell me how much", "memory there is."]


async def test_an_unfinished_line_waits_and_the_rest_joins_it_as_one_line():
    audio = silence(0.2) + tone(0.4) + silence(0.5) + tone(0.4) + silence(0.5)
    asr = Lines("Tell me how much", "Tell me how much memory there is.")
    (line,) = await lines(audio, asr, wait_for_rest_ms=800)
    assert line.text == "Tell me how much memory there is." and line.joined
    first, again = asr.heard
    assert len(again) > len(first)  # heard again, with the rest


async def test_an_unfinished_line_with_nothing_after_is_taken_as_heard_once():
    audio = silence(0.2) + tone(0.4) + silence(1.5)
    asr = Lines("Tell me how much")
    (line,) = await lines(audio, asr, wait_for_rest_ms=600)
    assert line.text == "Tell me how much" and not line.joined
    assert len(asr.heard) == 1  # never heard again


def test_an_unfinished_line_waits_800_ms_by_default():
    assert Hearing(FakeMicrophone(b""), FakeVAD(), Lines()).wait_for_rest_ms == 800


async def test_a_finished_line_does_not_wait():
    audio = silence(0.2) + tone(0.4) + silence(0.5) + tone(0.4) + silence(0.5)
    heard = await lines(audio, Lines("What a day.", "Yes."), wait_for_rest_ms=800)
    assert [line.text for line in heard] == ["What a day.", "Yes."]


class SlowLines(Lines):
    """Lines, each taking ``seconds`` to recognize; ``fail`` lines raise as an unreachable server would."""

    def __init__(self, *texts: str, seconds: float = 0.0, fail: tuple[int, ...] = ()) -> None:
        super().__init__(*texts)
        self.seconds, self.fail, self.asked = seconds, fail, 0

    async def transcribe(self, pcm: bytes) -> Transcript:
        self.asked += 1
        await asyncio.sleep(self.seconds)
        if self.asked in self.fail:
            from speech_basis.hearing.asr import ASRError

            self.texts.pop(0)
            raise ASRError("Parakeet is not reachable.")
        return await super().transcribe(pcm)


async def test_a_wait_cut_short_by_a_timeout_loses_nothing_and_the_next_wait_hears_the_line():
    audio = silence(0.6) + tone(0.4) + silence(0.6)
    asr = SlowLines("What time is it?", seconds=0.3)
    async with Hearing(FakeMicrophone(audio), FakeVAD(), asr, wait_for_rest_ms=0) as hearing:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(anext(hearing), 0.2)  # before anything was said
        waiting = asyncio.ensure_future(anext(hearing))
        while not asr.asked:  # until recognition has begun
            await asyncio.sleep(0.01)
        waiting.cancel()  # in the middle of recognizing it, as a timeout would
        await asyncio.gather(waiting, return_exceptions=True)
        line = await anext(hearing)  # the same utterance, recognized again: nothing lost
        assert line.text == "What time is it?" and asr.asked == 2
        with pytest.raises(StopAsyncIteration):
            await anext(hearing)


async def test_an_utterance_that_cannot_be_recognized_is_skipped_and_hearing_goes_on():
    from speech_basis.hearing.asr import ASRError

    audio = silence(0.2) + tone(0.4) + silence(0.5) + tone(0.4) + silence(0.5)
    asr = SlowLines("Lost.", "Heard.", fail=(1,))
    async with Hearing(FakeMicrophone(audio), FakeVAD(), asr, wait_for_rest_ms=0) as hearing:
        with pytest.raises(ASRError):
            await anext(hearing)
        assert (await anext(hearing)).text == "Heard."


async def test_a_task_that_once_swallowed_a_cancellation_still_hears_each_utterance_once():
    task = asyncio.current_task()
    assert task is not None
    task.cancel()
    try:
        await asyncio.sleep(1)
    except asyncio.CancelledError:
        pass  # swallowed without task.uncancel(): its cancelling() stays above zero
    audio = silence(0.2) + tone(0.4) + silence(0.5) + tone(0.4) + silence(0.5)
    asr = Lines("One.", "Two.", "Three.")
    async with Hearing(FakeMicrophone(audio), FakeVAD(), asr, wait_for_rest_ms=0) as hearing:
        assert [heard.text async for heard in hearing] == ["One.", "Two."]  # two utterances, two lines
    task.uncancel()


async def test_with_on_recognition_error_an_async_for_goes_on_past_a_failed_utterance():
    audio = silence(0.2) + tone(0.4) + silence(0.5) + tone(0.4) + silence(0.5)
    failures = []
    asr = SlowLines("Lost.", "Heard.", fail=(1,))
    hearing = Hearing(
        FakeMicrophone(audio), FakeVAD(), asr, wait_for_rest_ms=0, on_recognition_error=failures.append
    )
    async with hearing:
        assert [heard.text async for heard in hearing] == ["Heard."]
    assert [str(error) for error in failures] == ["Parakeet is not reachable."]


class NoBargeIn:
    def segmenter(self):
        return SileroSegmenter(Loudness(), SileroProfile(end_silence_ms=300, pre_roll_ms=100, barge_in=None))


async def told_speech(audio: bytes, hold_at: float | None = None, vad=None) -> tuple[list, list]:
    """What on_speech was told, and the lines heard; held ``hold_at`` seconds in, if given."""
    told: list = []
    asr, vad = Lines("Hello.", "Again."), vad or FakeVAD()
    async with Hearing(FakeMicrophone(audio), vad, asr, watch_health=False, on_speech=told.append) as h:
        if hold_at is not None:
            await asyncio.sleep(hold_at)
            await h.hold()
            await asyncio.sleep(len(audio) / 2 / SAMPLE_RATE - hold_at + 0.2)
            return told, []
        return told, [line.text async for line in h]


async def test_on_speech_is_told_as_each_utterance_begins_and_ends():
    told, heard = await told_speech(silence(0.2) + tone(0.4) + silence(0.5) + tone(0.4) + silence(0.5))
    assert told == [True, False, True, False] and heard == ["Hello.", "Again."]


async def test_on_speech_is_told_of_speech_too_short_to_be_a_line():
    told, heard = await told_speech(silence(0.2) + tone(0.1) + silence(0.5))
    assert told == [True, False] and heard == []


async def test_a_hold_without_barge_in_lets_the_speech_under_way_go_and_says_so():
    told, _ = await told_speech(silence(0.2) + tone(1.0) + silence(0.5), hold_at=0.6, vad=NoBargeIn())
    assert told == [True, False]


async def test_with_barge_in_speech_under_way_at_a_hold_is_carried_and_heard_on():
    told, _ = await told_speech(silence(0.2) + tone(1.0) + silence(0.5), hold_at=0.6)
    assert told == [True, False, True, False]  # a candidate while held, taken over, then ended

"""Barge-in: talking over speaking lowers its voice, then stops it; what was heard is reported, and what the
person said is the next line, from just before their first word. Only observing, the same is seen and
nothing changes."""

import asyncio
import math
from array import array

import pytest

from speech_basis.hearing.asr import Transcript
from speech_basis.hearing.barge_in import (
    ACT,
    CANDIDATE,
    CONFIRMED,
    LAPSED,
    OBSERVE,
    BargeIn,
    Interruption,
)
from speech_basis.hearing.hearing import Hearing
from speech_basis.hearing.vad import SAMPLE_RATE, SileroProfile
from speech_basis.speaking.speaking import Speaking
from tests.test_hearing import FakeMicrophone, FakeVAD, Loudness
from tests.test_speaking import FakeSpeaker, FakeTTS

LONG = "One sentence here. Two sentences here. Three sentences here. Four. Five. Six. Seven. Eight."


class FakeHearing:
    """Hands ``stages`` to speaking, ``every`` seconds apart, once it holds."""

    def __init__(self, *stages: str, every: float = 0.15) -> None:
        self.stages, self.every, self.on_interruption = list(stages), every, None
        self.barge_in = BargeIn()
        self.held = self.released = 0
        self.observing = None

    async def hold(self, observe=False):
        self.held, self.observing = self.held + 1, observe
        asyncio.get_running_loop().create_task(self._play())

    async def release(self):
        self.released += 1

    async def _play(self):
        for stage in self.stages:
            await asyncio.sleep(self.every)
            if self.on_interruption is not None:
                self.on_interruption(Interruption(stage, 0, 1, 0))


def speaking(hearing, speaker=None) -> Speaking:
    return Speaking(speaker or FakeSpeaker(pace=0.1), FakeTTS(), normalize=None, hearing=hearing)


async def test_a_confirmed_interruption_stops_speaking_and_says_what_was_heard():
    hearing, speaker = FakeHearing(CANDIDATE, CONFIRMED), FakeSpeaker(pace=0.1)
    spoken = await speaking(hearing, speaker).say(LONG, barge_in=True)
    assert spoken.interrupted and speaker.stopped == 1
    first = spoken.sentences[0]
    assert 0 < first.heard_seconds <= first.seconds
    assert spoken.heard_text.startswith("One sentence here.") and "Eight." not in spoken.heard_text
    assert hearing.held == hearing.released == 1
    assert speaker.gain == 1.0  # its level is restored for the next say


async def test_a_candidate_lowers_its_voice_and_a_lapse_restores_it():
    hearing, speaker = FakeHearing(CANDIDATE, LAPSED, every=0.2), FakeSpeaker(pace=0.1)  # 1.6 s of speech
    spoken = await speaking(hearing, speaker).say(LONG, barge_in=True)
    assert not spoken.interrupted
    duck = SileroProfile().barge_in.duck_gain
    assert duck in speaker.gains and speaker.gains[-1] == 1.0
    assert [s.heard_seconds for s in spoken.sentences] == [s.seconds for s in spoken.sentences]


async def test_each_stage_is_kept_with_whether_it_was_acted_on():
    hearing = FakeHearing(CANDIDATE, CONFIRMED)
    spoken = await speaking(hearing).say(LONG, barge_in=ACT)
    assert [(o.stage, o.acted) for o in spoken.overlaps] == [(CANDIDATE, True), (CONFIRMED, True)]
    assert all(o.began_at <= o.decided_at for o in spoken.overlaps) and hearing.observing is False


async def test_observing_sees_each_stage_and_changes_nothing():
    hearing, speaker = FakeHearing(CANDIDATE, CONFIRMED, LAPSED), FakeSpeaker(pace=0.1)
    spoken = await speaking(hearing, speaker).say(LONG, barge_in=OBSERVE)
    assert [(o.stage, o.acted) for o in spoken.overlaps] == [(CANDIDATE, False), (CONFIRMED, False)] + [
        (LAPSED, False)
    ]
    assert not spoken.interrupted and speaker.stopped == 0 and set(speaker.gains) == {1.0}
    assert spoken.heard_text == spoken.text and hearing.observing is True
    assert hearing.held == hearing.released == 1


async def test_barge_in_is_off_observe_or_act():
    with pytest.raises(ValueError, match="off, observe, act"):
        await speaking(FakeHearing()).say("Hello.", barge_in="sometimes")


async def test_without_barge_in_nothing_is_held():
    hearing = FakeHearing(CANDIDATE, CONFIRMED)
    spoken = await speaking(hearing).say("One. Two.")
    assert not spoken.interrupted and hearing.held == 0


async def test_barge_in_needs_something_to_listen_with():
    with pytest.raises(ValueError, match="hearing=hearing"):
        await Speaking(FakeSpeaker(), FakeTTS(), normalize=None).say("Hello.", barge_in=True)


def tone(seconds: float, at: int = 0) -> bytes:
    n = round(seconds * SAMPLE_RATE)
    return array(
        "h", (int(3000 * math.sin(2 * math.pi * 220 * (i + at) / SAMPLE_RATE)) for i in range(n))
    ).tobytes()


class Interrupting(FakeVAD):
    def segmenter(self):
        from speech_basis.hearing.vad import SileroSegmenter

        profile = SileroProfile(end_silence_ms=300, pre_roll_ms=100, barge_in=BargeIn())
        return SileroSegmenter(Loudness(), profile)


class Heard:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        pass

    def __init__(self):
        self.heard = []

    async def transcribe(self, pcm):
        self.heard.append(pcm)
        return Transcript("Wait, stop.", 1.0)


async def test_talking_over_speaking_stops_it_and_becomes_the_next_line():
    # Quiet for a second while it speaks, then someone talks for half a second, then quiet again.
    quiet = bytes(2 * SAMPLE_RATE)
    microphone = FakeMicrophone(quiet + tone(0.5) + quiet)
    asr = Heard()
    async with Hearing(microphone, Interrupting(), asr, watch_health=False) as hearing:
        speaker = FakeSpeaker(pace=0.1)
        talk = Speaking(speaker, FakeTTS(), normalize=None, hearing=hearing)
        spoken = await talk.say(LONG, barge_in=True)
        assert spoken.interrupted and speaker.stopped == 1
        line = await anext(aiter(hearing))
    assert line.text == "Wait, stop."
    # Its first word, and the pre-roll before it: the utterance begins before the speech did.
    assert line.utterance.start < line.utterance.onset <= SAMPLE_RATE + 1024
    assert len(asr.heard[0]) >= 2 * round(0.5 * SAMPLE_RATE)


async def overlaps_over(mode: str) -> tuple[list, list]:
    """What speaking saw of the same talking over it, with ``mode``; and the line heard next, if any."""
    quiet = bytes(2 * SAMPLE_RATE)
    asr = Heard()
    async with Hearing(
        FakeMicrophone(quiet + tone(0.5) + quiet), Interrupting(), asr, watch_health=False
    ) as h:
        talk = Speaking(FakeSpeaker(pace=0.15), FakeTTS(), normalize=None, hearing=h)  # 2.4 s of speech
        spoken = await talk.say(LONG, barge_in=mode)
        try:
            lines = [await asyncio.wait_for(anext(aiter(h)), 1.5)]
        except (TimeoutError, StopAsyncIteration):  # none came, or the recording ended first
            lines = []
    return spoken.overlaps, lines


async def test_observing_reports_what_acting_does_on_the_same_audio_and_lets_it_go():
    acted, heard_acting = await overlaps_over(ACT)
    observed, heard_observing = await overlaps_over(OBSERVE)
    assert [o.stage for o in acted] == [CANDIDATE, CONFIRMED]
    assert [o.stage for o in observed] == [CANDIDATE, CONFIRMED, LAPSED]  # then it fell quiet
    for one, other in zip(acted, observed, strict=False):
        assert one.utterance == other.utterance
        assert one.decided_at - one.began_at == pytest.approx(other.decided_at - other.began_at, abs=0.05)
    assert len(heard_acting) == 1 and heard_observing == []  # what was said over it is let go


class LateSpeaker(FakeSpeaker):
    """An output whose sound is heard ``latency`` seconds after it is written, as a robot's speaker is."""

    def __init__(self, latency: float, pace: float = 0.1) -> None:
        super().__init__(pace)
        self.latency = latency

    @property
    def played_seconds(self) -> float:
        return max(0.0, self.written_seconds - self.latency)


async def test_an_interruption_counts_as_heard_only_what_the_output_has_let_be_heard():
    speaker = LateSpeaker(latency=0.25)
    spoken = await speaking(FakeHearing(CANDIDATE, CONFIRMED), speaker).say(LONG, barge_in=True)
    assert spoken.interrupted and speaker.written_seconds > 0.25
    heard = sum(sentence.heard_seconds for sentence in spoken.sentences)
    assert heard == pytest.approx(speaker.written_seconds - 0.25)  # what was still on its way is not heard

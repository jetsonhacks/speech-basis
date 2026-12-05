"""Partials: the utterance so far, cut every ``partial_every_ms`` of speech and recognized while it is spoken,
one at a time; a late one let go; joined to an unfinished line; marked when said over speaking."""

import asyncio

from speech_basis.hearing.asr import Transcript
from speech_basis.hearing.barge_in import BargeIn
from speech_basis.hearing.fillers import without_filled_pauses
from speech_basis.hearing.hearing import Hearing
from speech_basis.hearing.vad import SAMPLE_RATE, WINDOW, PartialCut, SileroProfile, SileroSegmenter
from tests.test_hearing import FakeMicrophone, Loudness, silence, tone
from tests.test_vad import QUIET, SURE, FakeModel, feed_in, numbered

EVERY = SileroProfile(end_silence_ms=300, pre_roll_ms=100, partial_every_ms=400)
WORDS = "uh tell me about the island and the bridge beside it please".split()


def cuts(events):
    return [event for event in events if isinstance(event, PartialCut)]


# The segmenter's cut


def test_the_utterance_so_far_is_cut_every_400_ms_of_speech_and_never_in_silence():
    script = [QUIET] * 10 + [SURE] * 45 + [QUIET] * 30
    stream = numbered(len(script) * WINDOW)
    profile = SileroProfile(pre_roll_ms=100, partial_every_ms=400)
    segmenter = SileroSegmenter(FakeModel(script=script), profile)
    events = feed_in(segmenter, stream)
    found, (line,) = cuts(events), [e for e in events if not isinstance(e, PartialCut)]
    first = 11 * WINDOW  # the end of the first speech window: 400 ms is 12.5 windows, so every 13th after it
    assert [cut.at for cut in found] == [first + 13 * n * WINDOW for n in (1, 2, 3)]
    for cut in found:  # the stream's own samples, from the utterance's start
        assert cut.number == 1 and cut.pcm == stream[2 * line.start : 2 * cut.at]
    assert all(cut.at <= line.last_speech for cut in found)


def test_without_partial_every_ms_nothing_is_cut():
    script = [QUIET] * 10 + [SURE] * 45 + [QUIET] * 30
    segmenter = SileroSegmenter(FakeModel(script=script), SileroProfile())
    assert cuts(feed_in(segmenter, numbered(len(script) * WINDOW))) == []


def test_speech_captured_over_the_application_is_cut_too_as_the_utterance_it_would_be():
    # A candidate (0.95), then speech (0.55) that keeps it going but never confirms it (below 0.6).
    script = [QUIET] * 20 + [SURE] + [0.55] * 40 + [QUIET] * 10
    segmenter = SileroSegmenter(FakeModel(script=script), SileroProfile(partial_every_ms=400))
    segmenter.hold()
    found = cuts(feed_in(segmenter, numbered(61 * WINDOW)))
    assert [cut.at for cut in found] == [(21 + 13 * n) * WINDOW for n in (1, 2, 3)]
    assert {cut.number for cut in found} == {1} and segmenter.under_way == 1 and segmenter.held


# Hearing's partials


class Growing:
    """The words heard so far: one for every 0.15 s of audio, after ``delay`` seconds; keeps what it was
    sent. ``first``, if given, is what the first utterance heard is."""

    def __init__(self, delay: float = 0.0, first: str | None = None) -> None:
        self.delay, self.first, self.sent = delay, first, []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        pass

    async def transcribe(self, pcm: bytes) -> Transcript:
        self.sent.append(len(pcm))
        await asyncio.sleep(self.delay)
        if self.first is not None and len(self.sent) == 1:
            return Transcript(self.first, 1.0)
        return Transcript(" ".join(WORDS[: round(len(pcm) / 2 / SAMPLE_RATE / 0.15)]), 1.0)


class Every:
    def __init__(self, profile: SileroProfile = EVERY) -> None:
        self.profile = profile

    def segmenter(self):
        return SileroSegmenter(Loudness(), self.profile)


async def heard(audio: bytes, asr, profile=EVERY, wait_for_rest_ms=0) -> tuple[list, list]:
    """The partials handed on, each with when it came, and the lines heard."""
    partials: list = []
    on_partial = lambda partial: partials.append((partial, asyncio.get_running_loop().time()))  # noqa: E731
    async with Hearing(
        FakeMicrophone(audio),
        Every(profile),
        asr,
        wait_for_rest_ms=wait_for_rest_ms,
        watch_health=False,
        on_partial=on_partial,
    ) as hearing:
        lines = [(line, asyncio.get_running_loop().time()) async for line in hearing]
    return partials, lines


async def test_the_text_grows_as_it_is_spoken_then_the_whole_line_is_heard():
    partials, lines = await heard(silence(0.2) + tone(1.6) + silence(0.6), Growing())
    ((line, line_at),) = lines
    assert len(partials) >= 3 and all(at < line_at for _, at in partials)
    said = [partial for partial, _ in partials]
    assert [p.seconds for p in said] == sorted(p.seconds for p in said) and said[0].seconds < 0.7
    assert all(p.utterance == 1 and not p.over_speaking and p.joined is None for p in said)
    assert all(p.text == without_filled_pauses(p.raw) for p in said)
    assert said[-1].raw != line.raw and line.text.startswith(said[-1].text)  # the line is recognized afresh


async def test_partials_are_off_by_default():
    profile = SileroProfile(end_silence_ms=300, pre_roll_ms=100)
    partials, lines = await heard(silence(0.2) + tone(1.6) + silence(0.6), Growing(), profile)
    assert partials == [] and len(lines) == 1


async def test_one_is_out_at_a_time_and_one_whose_utterance_has_ended_is_let_go():
    # Cut at 0.4, 0.8 and 1.2 s of speech; each takes 0.5 s to recognize; the utterance ends at 1.6 s.
    asr = Growing(delay=0.5)
    partials, lines = await heard(silence(0.2) + tone(1.3) + silence(0.6), asr)
    (line,) = [line for line, _ in lines]
    sent_partials = [size for size in asr.sent if size < len(line.utterance.pcm)]
    assert len(sent_partials) == 2  # the cut at 0.8 s came while the first was out
    assert len(partials) == 1  # the one cut at 1.2 s came back after the utterance had ended


async def test_while_an_unfinished_line_waits_a_partial_says_the_two_joined():
    audio = silence(0.2) + tone(0.4) + silence(0.5) + tone(1.2) + silence(0.6)
    partials, lines = await heard(audio, Growing(first="Tell me how much"), wait_for_rest_ms=800)
    rest = [partial for partial, _ in partials if partial.utterance == 2]
    assert rest and all(p.joined == f"Tell me how much {p.text}" for p in rest)
    assert [line.joined for line, _ in lines] == [True]


async def test_speech_said_over_speaking_has_partials_marked_so():
    profile = SileroProfile(end_silence_ms=300, pre_roll_ms=100, partial_every_ms=400, barge_in=BargeIn())
    partials: list = []
    microphone = FakeMicrophone(silence(0.6) + tone(1.2) + silence(0.6))
    async with Hearing(
        microphone, Every(profile), Growing(), watch_health=False, on_partial=partials.append
    ) as hearing:
        await hearing.hold()
        await asyncio.sleep(2.2)
        await hearing.release()
    assert partials and all(p.over_speaking and p.utterance == 1 for p in partials)

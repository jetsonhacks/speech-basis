"""The overlap hook: what is said over speaking decides whether it stops. The voice is lowered as ever; the
hook hears each partial and the whole line, and answers stop, carry on (the speech let go) or stay ducked."""

import asyncio

import pytest

from speech_basis.hearing.barge_in import ACT, OBSERVE, BargeIn
from speech_basis.hearing.hearing import Heard, Hearing
from speech_basis.hearing.partials import Partial
from speech_basis.hearing.vad import SileroProfile
from speech_basis.speaking.overlapping import CARRY_ON, DUCK, STOP
from speech_basis.speaking.speaking import Speaking
from tests.test_barge_in import LONG
from tests.test_hearing import FakeMicrophone, silence, tone
from tests.test_partials import Every, Growing
from tests.test_speaking import FakeSpeaker, FakeTTS

PROFILE = SileroProfile(end_silence_ms=300, pre_roll_ms=100, partial_every_ms=400, barge_in=BargeIn())
DUCKED = BargeIn().duck_gain


async def talked_over(hook, then_wait: float = 1.0):
    """Speaking 3.2 s of speech, talked over from 1 s to 2 s; what it said, its speaker, and the next line."""
    microphone = FakeMicrophone(silence(1.0) + tone(1.0) + silence(2.5))
    async with Hearing(microphone, Every(PROFILE), Growing(), watch_health=False) as hearing:
        speaker = FakeSpeaker(pace=0.2)
        talk = Speaking(speaker, FakeTTS(), normalize=None, hearing=hearing)
        spoken = await talk.say(LONG, barge_in=ACT, on_overlap=hook)
        try:
            line = await asyncio.wait_for(anext(aiter(hearing)), then_wait)
        except (TimeoutError, StopAsyncIteration):
            line = None
    return spoken, speaker, line


async def test_it_stays_ducked_through_the_partials_and_stops_at_the_whole_line():
    said = []

    def hook(heard):
        said.append(heard)
        return STOP if isinstance(heard, Heard) else DUCK

    spoken, speaker, line = await talked_over(hook)
    partials = [one for one in said if isinstance(one, Partial)]
    assert partials and all(one.over_speaking for one in partials)
    assert isinstance(said[-1], Heard) and spoken.interrupted and speaker.stopped == 1
    ducked = speaker.gains[speaker.gains.index(DUCKED) :]
    assert set(ducked) == {DUCKED}  # Silero's confirmation did not stop it, nor bring the voice back
    assert line is not None and line.text == said[-1].text  # the person's turn: the line said over it


async def test_carrying_on_brings_the_voice_back_and_lets_the_speech_go():
    said = []

    def hook(heard):
        said.append(heard)
        return CARRY_ON

    spoken, speaker, line = await talked_over(hook)
    assert not spoken.interrupted and speaker.stopped == 0 and speaker.gains[-1] == 1.0
    assert len(said) == 1 and isinstance(said[0], Partial)  # nothing more of what was let go
    assert line is None  # never a line


async def test_an_answer_may_come_later():
    async def hook(heard):
        await asyncio.sleep(0.05)
        return STOP

    spoken, speaker, _ = await talked_over(hook)
    assert spoken.interrupted and speaker.stopped == 1


async def test_a_hook_that_fails_stops_speaking_and_its_error_is_raised():
    def hook(heard):
        raise RuntimeError("the rule broke")

    with pytest.raises(RuntimeError, match="the rule broke"):
        await talked_over(hook)


async def test_an_answer_that_is_none_of_the_three_is_an_error():
    with pytest.raises(ValueError, match="stop, carry on, duck"):
        await talked_over(lambda heard: "maybe")


@pytest.mark.parametrize("mode", [OBSERVE, False])
async def test_the_hook_decides_what_barge_in_does_so_it_needs_act(mode):
    talk = Speaking(FakeSpeaker(), FakeTTS(), normalize=None)
    with pytest.raises(ValueError, match="barge_in=ACT"):
        await talk.say("Hello.", barge_in=mode, on_overlap=lambda heard: STOP)

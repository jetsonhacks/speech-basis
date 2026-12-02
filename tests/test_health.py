"""The microphone's health: quiet is fine, muted is intentional, a stall is reopened once, and a device that
stalls again is reported, not retried."""

import asyncio

import pytest

from speech_basis.hearing import health as mic_health
from speech_basis.hearing import microphone as microphone_module
from speech_basis.hearing.asr import Transcript
from speech_basis.hearing.health import CONFIRMED, MUTED, NO_DATA, OK, SUSPECTED, MicHealth, _volumes
from speech_basis.hearing.hearing import Hearing
from speech_basis.hearing.microphone import Microphone, MicrophoneStopped


class Clock:
    def __init__(self, now=1000.0):
        self.now = now

    def __call__(self):
        return self.now


def watch(muted=False):
    clock = Clock()
    return MicHealth(lambda: muted, clock), clock


SILENCE = bytes([3, 0, 253, 255]) * 240  # a quiet room: tiny, never exactly zero
ZEROS = bytes(960)


def feed_for(health, clock, pcm, seconds, step=0.03):
    for _ in range(round(seconds / step)):
        health.feed(pcm)
        clock.now += step


async def test_a_quiet_room_is_healthy():
    health, clock = watch()
    feed_for(health, clock, SILENCE, 30.0)
    assert (await health.check(speaking=False, capturing=False)).state == OK


async def test_zeros_from_a_muted_source_are_intentional_and_never_reopened():
    health, clock = watch(muted=True)
    feed_for(health, clock, ZEROS, 3.0)
    verdict = await health.check(speaking=False, capturing=False)
    assert verdict.state == MUTED and not verdict.restart and "PipeWire: muted" in verdict.detail


async def test_zeros_from_an_unmuted_source_are_a_suspected_stall_reopened_once():
    health, clock = watch()
    feed_for(health, clock, ZEROS, 1.5)
    assert (
        await health.check(speaking=False, capturing=False)
    ).state == OK  # not yet: far longer than any real silence
    feed_for(health, clock, ZEROS, 1.0)
    verdict = await health.check(speaking=False, capturing=False)
    assert verdict.state == SUSPECTED and verdict.restart and "not muted" in verdict.detail


async def test_a_stall_is_never_reopened_while_speaking_or_while_a_line_is_captured():
    health, clock = watch()
    feed_for(health, clock, ZEROS, 2.5)
    assert not (await health.check(speaking=True, capturing=False)).restart
    assert not (await health.check(speaking=False, capturing=True)).restart
    assert (await health.check(speaking=False, capturing=False)).restart  # once quiet


async def test_zeros_again_after_the_reopening_confirm_the_device_and_are_not_retried():
    health, clock = watch()
    feed_for(health, clock, ZEROS, 2.5)
    assert (await health.check(speaking=False, capturing=False)).restart
    health.restarted()
    feed_for(health, clock, ZEROS, 2.5)
    verdict = await health.check(speaking=False, capturing=False)
    assert verdict.state == CONFIRMED and not verdict.restart and "after reopening" in verdict.detail
    clock.now += 60.0
    feed_for(health, clock, ZEROS, 2.5)
    assert not (await health.check(speaking=False, capturing=False)).restart


async def test_sound_after_a_reopening_is_healthy_again_and_says_how_long_it_took():
    health, clock = watch()
    feed_for(health, clock, ZEROS, 2.5)
    await health.check(speaking=False, capturing=False)
    health.restarted()
    feed_for(health, clock, SILENCE, 1.0)
    verdict = await health.check(speaking=False, capturing=False)
    assert verdict.state == OK and "1 reopening" in verdict.detail


async def test_a_stream_that_stops_mid_utterance_is_reopened_all_the_same_but_never_while_speaking():
    """The segmenter was left "capturing" when pw-record stopped mid-line: no samples, no capture."""
    health, clock = watch()
    clock.now += mic_health.NO_DATA_SECONDS + 0.5
    assert not (await health.check(speaking=True, capturing=True)).restart
    assert (await health.check(speaking=False, capturing=True)).restart


async def test_a_stream_that_delivers_nothing_is_reopened_and_reopenings_are_bounded():
    health, clock = watch()
    restarts = 0
    for _ in range(10):
        clock.now += mic_health.NO_DATA_SECONDS + 0.5
        verdict = await health.check(speaking=False, capturing=False)
        assert verdict.state == NO_DATA
        if verdict.restart:
            restarts += 1
            health.restarted()
        clock.now += mic_health.CONFIRM_WITHIN_SECONDS
    assert restarts == mic_health.MAX_RESTARTS


async def test_a_slow_answer_about_mute_does_not_hold_up_the_rest_of_the_program():
    """No clock: the mute query waits for something only the event loop can do. Asked on the loop itself, it
    would wait in vain (and report so); asked off it, the loop does it at once."""
    import asyncio
    import threading

    loop_ran = threading.Event()

    def pactl_waiting_for_the_loop():
        return not loop_ran.wait(timeout=5)  # stands in for a slow pactl; False: not muted

    clock = Clock()
    health = MicHealth(pactl_waiting_for_the_loop, clock)
    feed_for(health, clock, ZEROS, 2.5)
    asyncio.get_running_loop().call_soon(loop_ran.set)  # the loop's own work, while pactl is asked
    verdict = await health.check(speaking=False, capturing=False)
    assert loop_ran.is_set() and verdict.state == SUSPECTED and "not muted" in verdict.detail


def test_pactl_s_volume_line_is_read_per_channel():
    text = (
        "Volume: front-left: 65536 / 100% / 0.00 dB,   front-right: 32768 /  50% / -18.06 dB\n"
        "        balance -0.50\n"
    )
    assert _volumes(text) == {"front-left": 100, "front-right": 50}


class StallingMicrophone:
    """Its first stream delivers only exact zeros; once reopened, a quiet room, a line, and the end."""

    def __init__(self, line: bytes) -> None:
        self.line, self.openings, self.audio, self.at = line, 0, b"", 0
        self.target = None

    async def open(self):
        self.openings += 1
        self.audio = ZEROS * 200 if self.openings == 1 else SILENCE * 10 + self.line + SILENCE * 40
        self.at = 0

    async def close(self):
        self.audio = b""

    async def read(self) -> bytes:
        await asyncio.sleep(0.03)
        piece, self.at = self.audio[self.at : self.at + 960], self.at + 960
        return piece


async def test_hearing_reopens_a_stalled_microphone_and_hears_the_new_stream():
    from tests.test_hearing import FakeVAD, Lines, tone

    class Asr(Lines):
        async def transcribe(self, pcm):
            return Transcript("Hello there.", 1.0)

    microphone, reports = StallingMicrophone(tone(0.4)), []
    hearing = Hearing(microphone, FakeVAD(), Asr(), on_health=lambda state, detail: reports.append(state))
    async with hearing:
        lines = [heard.text async for heard in hearing]
    assert microphone.openings == 2
    assert reports[:2] == [SUSPECTED, SUSPECTED]  # the stall, then the reopening it brings about
    assert OK in reports  # samples again
    assert lines == ["Hello there."]


class StoppingMicrophone:
    """PipeWire's recording ends by itself on its first ``stops`` openings; then a line, and the end."""

    def __init__(self, line: bytes, stops: int) -> None:
        self.line, self.stops, self.openings, self.audio, self.at = line, stops, 0, b"", 0

    async def open(self):
        self.openings += 1
        self.audio, self.at = SILENCE * 10 + self.line + SILENCE * 40, 0

    async def close(self):
        pass

    async def read(self) -> bytes:
        await asyncio.sleep(0.03)
        if self.openings <= self.stops:
            raise MicrophoneStopped("The recording stopped.")
        piece, self.at = self.audio[self.at : self.at + 960], self.at + 960
        return piece


async def hear_stopping(microphone, monkeypatch, watch_health=True) -> list[str]:
    from tests.test_hearing import FakeVAD, Lines

    class Asr(Lines):
        async def transcribe(self, pcm):
            return Transcript("Hello there.", 1.0)

    monkeypatch.setattr(mic_health, "NO_DATA_SECONDS", 0.3)  # seconds, not minutes, before each reopening
    monkeypatch.setattr(mic_health, "CONFIRM_WITHIN_SECONDS", 0.5)
    async with Hearing(microphone, FakeVAD(), Asr(), watch_health=watch_health) as hearing:
        return [heard.text async for heard in hearing]


async def test_a_microphone_that_stops_is_reopened_and_heard_again(monkeypatch):
    from tests.test_hearing import tone

    microphone = StoppingMicrophone(tone(0.4), stops=1)
    assert await hear_stopping(microphone, monkeypatch) == ["Hello there."]
    assert microphone.openings == 2


async def test_a_microphone_that_does_not_come_back_ends_hearing_with_why(monkeypatch):
    microphone = StoppingMicrophone(b"", stops=99)
    with pytest.raises(MicrophoneStopped):
        await hear_stopping(microphone, monkeypatch)
    assert microphone.openings == 1 + mic_health.MAX_RESTARTS


async def test_without_the_health_watch_a_microphone_that_stops_ends_hearing_at_once(monkeypatch):
    microphone = StoppingMicrophone(b"", stops=99)
    with pytest.raises(MicrophoneStopped):
        await asyncio.wait_for(hear_stopping(microphone, monkeypatch, watch_health=False), 1.0)
    assert microphone.openings == 1


async def test_pipewire_s_recording_ending_is_a_stop_but_a_given_recording_s_is_its_end(monkeypatch):
    monkeypatch.setattr(microphone_module, "pw_record", lambda target: ["true"])  # ends at once
    live = Microphone(target="a microphone")
    async with live:
        with pytest.raises(MicrophoneStopped):
            while await live.read():
                pass
    async with Microphone(command=["true"]) as recording:
        assert await recording.read() == b""

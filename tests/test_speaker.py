"""The speaker writes a short lead ahead of the clock, so it plays in time and stops at once."""

import asyncio
import time

import numpy as np

from speech_basis.speaking.speaker import BYTES_PER_SECOND, LEAD_SECONDS, RAMP, PipeWireSpeaker, pw_play


def silence(seconds: float) -> bytes:
    return bytes(round(seconds * BYTES_PER_SECOND) // 2 * 2)


def file_speaker(path) -> PipeWireSpeaker:
    return PipeWireSpeaker(command=["sh", "-c", f"cat > {path}"])


def test_the_player_is_pw_play_reading_raw_pcm_and_ends_with_this_program():
    command = pw_play()
    assert command[:4] == ["setpriv", "--pdeathsig", "KILL", "--"]  # no orphaned player after a crash
    assert command[4:] == [
        "pw-play",
        "--rate",
        "24000",
        "--channels",
        "1",
        "--format",
        "s16",
        "--latency",
        "30ms",
        "--media-role",
        "Communication",
        "-",
    ]
    assert pw_play("echo-cancel-sink")[-3:] == ["--target", "echo-cancel-sink", "-"]


async def test_audio_is_written_in_time_not_all_at_once(tmp_path):
    async with file_speaker(tmp_path / "out") as speaker:
        started = time.monotonic()
        await speaker.write(silence(0.8))
        written = time.monotonic() - started
        await speaker.finish()
        played = time.monotonic() - started
    assert 0.8 - LEAD_SECONDS - 0.1 <= written < 0.8  # held back to a lead ahead of the clock
    assert played >= 0.79  # finish waits until it has all played
    assert (tmp_path / "out").stat().st_size == len(silence(0.8))


async def test_stop_silences_at_once_and_the_next_write_reopens(tmp_path):
    speaker = file_speaker(tmp_path / "out")
    await speaker.open()
    writing = asyncio.create_task(speaker.write(silence(3.0)))
    await asyncio.sleep(0.2)
    started = time.monotonic()
    await speaker.stop()
    writing.cancel()
    assert time.monotonic() - started < 0.1
    assert (tmp_path / "out").stat().st_size < len(silence(1.0))  # the rest was never written
    await speaker.write(silence(0.1))  # a new player, after the stop
    await speaker.close()


async def test_a_gap_in_the_audio_is_counted_and_the_lead_starts_again(tmp_path):
    async with file_speaker(tmp_path / "out") as speaker:
        await speaker.write(silence(0.05))
        await asyncio.sleep(0.2)  # longer than the audio: the speaker runs dry
        await speaker.write(silence(0.05))
        assert speaker.underruns == 1
        assert 0.1 < speaker.underrun_seconds < 0.3


async def test_a_change_of_level_is_a_ramp_not_a_click(tmp_path):
    loud = np.full(2400, 10000, "<i2").tobytes()  # 0.1 s
    async with file_speaker(tmp_path / "out") as speaker:
        await speaker.write(loud)
        speaker.gain = 0.25  # someone may be talking over it: duck
        await speaker.write(loud)
    played = np.fromfile(tmp_path / "out", "<i2")
    ducked = played[2400:]
    assert played[2399] == 10000 and ducked[-1] == 2500
    assert np.abs(np.diff(ducked[: RAMP + 1].astype(int))).max() < 100  # 10 ms down, never a step of 7500


async def test_an_output_s_own_latency_is_heard_after_the_clock(tmp_path):
    speaker = PipeWireSpeaker(command=["sh", "-c", f"cat > {tmp_path / 'out'}"], output_latency=0.2)
    async with speaker:
        await speaker.write(silence(0.1))
        assert speaker.played_seconds == 0.0  # still on its way to the room
        await asyncio.sleep(0.35)
        assert speaker.played_seconds == 0.1
        await speaker.write(silence(0.1))
        started = time.monotonic()
        await speaker.finish()
        assert time.monotonic() - started >= 0.2  # what was written, and the latency after it


async def test_the_speaker_waits_by_its_own_clock_not_by_time(tmp_path):
    origin = time.monotonic()
    fast = lambda: origin + (time.monotonic() - origin) * 20  # noqa: E731 - a clock twenty times faster
    speaker = PipeWireSpeaker(command=["sh", "-c", f"cat > {tmp_path / 'out'}"], clock=fast)
    async with speaker:
        await speaker.write(silence(2.0))
        await speaker.finish()
    assert time.monotonic() - origin < 0.5  # 2 s by its clock, a tenth of that in time
    assert (tmp_path / "out").stat().st_size == len(silence(2.0))

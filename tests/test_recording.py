"""A recording of the conversation: the person on the left, the application on the right, on one timeline."""

import wave

import numpy as np

from speech_basis.audio import HEARING_RATE
from speech_basis.recording import HELD_SECONDS, RATE, Recording
from speech_basis.speaking.speaker import PipeWireSpeaker


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


class Device:
    recording = None


def tone(level: int, seconds: float, rate: int) -> bytes:
    return np.full(round(seconds * rate), level, "<i2").tobytes()


def sides(path) -> tuple[np.ndarray, np.ndarray]:
    with wave.open(str(path)) as wav:
        assert (wav.getnchannels(), wav.getframerate(), wav.getsampwidth()) == (2, RATE, 2)
        frames = np.frombuffer(wav.readframes(wav.getnframes()), "<i2").reshape(-1, 2)
    return frames[:, 0], frames[:, 1]


def first(side: np.ndarray, level: int) -> float:
    """When ``side`` first reaches ``level``, in seconds from the start."""
    return np.flatnonzero(side == level)[0] / RATE


async def test_the_person_is_on_the_left_and_the_speaker_on_the_right_each_when_it_sounded(tmp_path):
    clock, microphone, speaker = Clock(), Device(), Device()
    async with Recording(tmp_path / "demo.wav", microphone, speaker, clock) as recording:
        assert microphone.recording is speaker.recording is recording
        for _ in range(50):  # 1.6 s of the person, read 32 ms at a time
            clock.now += 0.032
            recording.heard(tone(1000, 0.032, HEARING_RATE))
        recording.played(tone(2000, 0.5, RATE), at=clock.now + 0.25)  # a lead ahead
        clock.now += 3 * HELD_SECONDS
        recording.heard(b"")
    assert microphone.recording is None and speaker.recording is None
    person, application = sides(tmp_path / "demo.wav")
    assert abs(np.count_nonzero(person == 1000) / RATE - 1.6) < 0.01  # every piece, raised to 24 kHz
    assert abs(first(application, 2000) - 1.85) < 0.01
    assert np.count_nonzero(application == 2000) == round(0.5 * RATE)


async def test_what_an_interruption_cut_off_is_not_in_the_recording(tmp_path):
    clock, speaker = Clock(), Device()
    async with Recording(tmp_path / "demo.wav", speaker=speaker, clock=clock) as recording:
        recording.played(tone(2000, 0.25, RATE), at=clock.now)
        recording.played(tone(2000, 0.25, RATE), at=clock.now + 0.25)
        clock.now += 0.1
        recording.silenced(clock.now)
    _, application = sides(tmp_path / "demo.wav")
    assert abs(np.count_nonzero(application) / RATE - 0.1) < 0.01


async def test_the_speaker_hands_the_recording_what_it_plays_and_when(tmp_path):
    speaker = PipeWireSpeaker(command=["sh", "-c", f"cat > {tmp_path / 'played'}"])
    async with speaker, Recording(tmp_path / "demo.wav", speaker=speaker):
        await speaker.write(tone(2000, 0.3, RATE))
        await speaker.finish()
    _, application = sides(tmp_path / "demo.wav")
    assert np.count_nonzero(application == 2000) == round(0.3 * RATE)
    assert first(application, 2000) < 0.05  # it began to play as soon as it was written


async def test_without_a_path_nothing_is_recorded(tmp_path):
    speaker = Device()
    async with Recording(None, speaker=speaker):
        assert speaker.recording is None
    assert list(tmp_path.iterdir()) == []

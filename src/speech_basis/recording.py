"""Recording: the conversation as it sounded, in one file, for demonstrations and videos.

    async with Recording("demo.wav", microphone, speaker):
        ...  # hear and speak as ever

The file is a stereo WAV at 24 kHz, both sides on one timeline from when the recording began:

* left, the person: what the microphone delivered, after echo cancellation, so the application's voice is
  not in it a second time, as an echo;
* right, the application: what the speaker played, quieter where it ducked, and cut off where it was
  interrupted.

A video editor can split the two sides and set each one's level. The recording listens at the devices, not
through streams of its own: the microphone hands it each piece hearing reads, and the speaker each piece it
plays, with when it plays. The microphone records at 16 kHz; its samples are raised to 24 kHz by a straight
line between each two, which is simple and enough for a voice.

The file is written as it goes, `HELD_SECONDS` behind, so a long recording holds little in memory, and a
program stopped with Ctrl-C still leaves a whole file. With no path, nothing is recorded.
"""

import time
import wave
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .audio import HEARING_RATE
from .audio import SPEAKING_RATE as RATE

if TYPE_CHECKING:  # devices are types here only: a recording never opens one
    from .hearing.microphone import Microphone
    from .speaking.speaker import PipeWireSpeaker

HELD_SECONDS = 1.0  # not yet written: the microphone's pieces come a little late, the speaker's a lead early
JUMP_SECONDS = 0.1  # a microphone piece this far from where the last one ended begins a new stretch
LEFT, RIGHT = 0, 1  # the person, the application


class Recording:
    """The microphone (left) and the speaker (right) recorded to ``path``, a stereo WAV, while it is open."""

    def __init__(
        self,
        path: str | Path | None,
        microphone: "Microphone | None" = None,
        speaker: "PipeWireSpeaker | None" = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.path = Path(path) if path is not None else None
        self.microphone, self.speaker, self._clock = microphone, speaker, clock
        self._wav: wave.Wave_write | None = None
        self._began = 0.0  # when the recording began, on the clock
        self._kept = np.zeros((0, 2), np.int16)  # the timeline not yet written, from sample `_written` on
        self._written = 0
        self._heard_end: int | None = None  # where the microphone's last piece ended, in samples
        self._last = 0.0  # the microphone's last sample, for raising the next piece to 24 kHz
        self._phase = 0.0  # where the next 24 kHz sample falls, in 16 kHz samples from `_last`
        self._odd = b""  # half a sample, left over from a piece cut mid-sample

    async def __aenter__(self) -> "Recording":
        if self.path is not None:
            self._wav = wave.open(str(self.path), "wb")
            self._wav.setnchannels(2)
            self._wav.setsampwidth(2)
            self._wav.setframerate(RATE)
            self._began = self._clock()
            for device in (self.microphone, self.speaker):
                if device is not None:
                    device.recording = self
        return self

    async def __aexit__(self, *_) -> None:
        if self._wav is None:
            return
        for device in (self.microphone, self.speaker):
            if device is not None:
                device.recording = None
        self._write(len(self._kept))
        self._wav.close()
        self._wav = None

    def heard(self, pcm: bytes) -> None:
        """A piece of the microphone's recording (16 kHz), just read: it ended a moment ago."""
        data, self._odd = self._odd + pcm, b""
        if len(data) % 2:
            data, self._odd = data[:-1], data[-1:]
        samples = self._raised(np.frombuffer(data, "<i2"))
        start = self._sample(self._clock()) - len(samples)
        if self._heard_end is not None and abs(start - self._heard_end) < JUMP_SECONDS * RATE:
            start = self._heard_end  # the next piece of the same stretch: right after the last
        self._heard_end = start + len(samples)
        self._place(LEFT, start, samples)
        self._catch_up()

    def played(self, pcm: bytes, at: float) -> None:
        """A piece the speaker plays (24 kHz), beginning ``at`` on the clock."""
        self._place(RIGHT, self._sample(at), np.frombuffer(pcm, "<i2"))
        self._catch_up()

    def silenced(self, at: float) -> None:
        """The speaker stopped ``at``: what it was to play after that never sounded."""
        cut = max(0, self._sample(at) - self._written)
        self._kept[cut:, RIGHT] = 0

    def _sample(self, at: float) -> int:
        return round((at - self._began) * RATE)

    def _raised(self, samples: np.ndarray) -> np.ndarray:
        """16 kHz ``samples`` at 24 kHz, a straight line between each two, carried on from the last piece."""
        if not len(samples):
            return np.zeros(0, np.int16)
        known = np.concatenate([[self._last], samples.astype(np.float64)])  # 0 is the last piece's end
        step = HEARING_RATE / RATE
        at = np.arange(self._phase, len(samples) + 1e-9, step)
        self._phase = at[-1] + step - len(samples)
        self._last = known[-1]
        return np.rint(np.interp(at, np.arange(len(known)), known)).astype(np.int16)

    def _place(self, channel: int, start: int, samples: np.ndarray) -> None:
        """``samples`` on one side of the timeline from sample ``start``; any part already written is late."""
        offset = start - self._written
        if offset < 0:
            samples, offset = samples[-offset:], 0
        end = offset + len(samples)
        if end > len(self._kept):
            self._kept = np.concatenate([self._kept, np.zeros((end - len(self._kept), 2), np.int16)])
        self._kept[offset:end, channel] = samples

    def _catch_up(self) -> None:
        """Write what no piece can still change: all but the last `HELD_SECONDS`."""
        self._write(self._sample(self._clock()) - round(HELD_SECONDS * RATE) - self._written)

    def _write(self, count: int) -> None:
        count = min(count, len(self._kept))
        if count > 0 and self._wav is not None:
            self._wav.writeframes(self._kept[:count].astype("<i2").tobytes())
            self._kept = self._kept[count:]
            self._written += count

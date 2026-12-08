"""The speaker: what speaking plays its audio on, and PipeWire's, written a short lead ahead so it can stop.

`Speaker` is what `Speaking` needs of any output: 16-bit mono PCM at 24 kHz written as it comes, a level it
can lower (`gain`), stopping at once, waiting for what was written to be heard, and how much of it has been
heard by now. An output that plays another way (through a robot's own audio pipeline, say) is a `Speaker` of
its own, converting to what its device takes. `PipeWireSpeaker` is the one the library has.

Audio is written to ``pw-play``, PipeWire's player, as raw 16-bit mono PCM at 24 kHz; PipeWire converts it
to whatever the device plays. Writing everything at once would be simplest, but then nothing could stop it:
whatever had been written would play out. So the speaker writes only `LEAD_SECONDS` ahead of the clock, a
piece at a time, and `stop` silences it after at most that lead and PipeWire's own short buffer.

Every wait is by the speaker's clock: it sleeps in short steps (`CLOCK_STEP_SECONDS`), reading the clock
each time, so a clock that is not the monotonic one (a test's, run faster than time) is waited for by its own
reading.

When the audio runs out before the next piece arrives (synthesis fell behind), the speaker has a gap: it is
counted in `underruns`, and the clock starts again when audio resumes, so the lead stays the same.

`gain` lowers the level of what is written from now on (1 is full): heard a lead later. `output_latency` is
the delay after the clock that the output is known to add, the device's own (0 unless told): what was
written is heard that much later, and `played_seconds` and `finish` count it. Speaking ducks to it
while someone may be talking over it. A change of level is a 10 ms ramp, not a step: a step mid-waveform is
a click.

`quiet_after_stop` estimates how long after `stop` returns the room goes quiet: what PipeWire still held
(`BUFFER_SECONDS`) and the output's own latency. An output of the application's own may say the same, for
`Spoken.quiet_at`; one that does not is taken to go quiet as `stop` returns.
"""

import asyncio
import time
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Protocol

import numpy as np

from .. import pipewire
from ..audio import SPEAKING_RATE as SAMPLE_RATE
from ..pipewire import Device

if TYPE_CHECKING:
    from ..recording import Recording

BYTES_PER_SECOND = SAMPLE_RATE * 2  # 16-bit mono
LEAD_SECONDS = 0.25  # written ahead of the clock: what stop can still let through
BUFFER_SECONDS = 0.03  # PipeWire's buffer for the stream: short, so stop is quick
LATENCY = f"{round(BUFFER_SECONDS * 1000)}ms"  # as pw-play takes it
RAMP = SAMPLE_RATE // 100  # 10 ms from one gain to the next
CLOCK_STEP_SECONDS = 0.02  # how often a wait reads the clock again


def pw_play(target: str | None = None) -> list[str]:
    """The ``pw-play`` command for raw 24 kHz mono PCM from stdin, to ``target`` or the default output."""
    command = ["pw-play", "--rate", str(SAMPLE_RATE), "--channels", "1", "--format", "s16"]
    command += ["--latency", LATENCY, "--media-role", "Communication"]
    if target:
        command += ["--target", target]
    return pipewire.guarded([*command, "-"])


class Speaker(Protocol):
    """What speaking plays on. Its audio is always 16-bit mono PCM at 24 kHz; an output converts it for its
    device. One task writes at a time."""

    gain: float  # the level from now on (1 is full), as soon as the output can apply it
    underruns: int  # gaps so far, where the audio ran out before more came

    async def open(self) -> None:
        """Be ready to play; kept open between sentences."""

    async def write(self, pcm: bytes) -> None:
        """Play ``pcm`` after what was written before it, waiting as the output needs to."""

    async def finish(self) -> None:
        """Wait until what was written has been heard."""

    async def stop(self) -> None:
        """Silence the output now: what it still held is dropped."""

    async def close(self) -> None:
        """Let what was written be heard, then close."""

    @property
    def written_seconds(self) -> float:
        """Seconds written since the current stretch of audio began."""
        ...

    @property
    def played_seconds(self) -> float:
        """Seconds of what was written heard by now: what an interruption let through."""
        ...


class PipeWireSpeaker:
    """One PipeWire output, opened by `open` (or ``async with``) and kept open between sentences.

    `write` waits, as it must, to stay a lead ahead of the clock; `stop` drops what is still to be heard;
    `finish` waits until what was written has played. One task writes at a time. ``target`` is a PipeWire
    node name, or a `Device` found by its card each time the speaker opens: one that is not connected raises
    `pipewire.DeviceMissing`, naming it, and nothing else plays in its place.
    """

    def __init__(
        self,
        target: str | Device | None = None,
        command: Sequence[str] | None = None,
        clock: Callable[[], float] = time.monotonic,
        output_latency: float = 0.0,
    ) -> None:
        self.device = target if isinstance(target, Device) else None
        self.target = None if isinstance(target, Device) else target
        self._given = list(command) if command is not None else None
        self._command = self._given if self._given is not None else pw_play(self.target)
        self._clock = clock
        self.output_latency = output_latency  # seconds after the clock that the output adds, if known
        self._process: asyncio.subprocess.Process | None = None
        self._began: float | None = None  # when the current stretch of audio began to play
        self._written = 0.0  # seconds written since then
        self.underruns = 0  # gaps: the audio ran out before more came
        self.underrun_seconds = 0.0
        self.recording: Recording | None = None  # set by a `Recording` while it records
        self.gain = 1.0  # the level of what is written from now on
        self._level = 1.0  # the gain the last piece ended at

    async def __aenter__(self) -> "PipeWireSpeaker":
        await self.open()
        return self

    async def __aexit__(self, *_) -> None:
        await self.close()

    async def open(self) -> None:
        """Start the player process, if it is not running."""
        if self._process is None or self._process.returncode is not None:
            if self.device is not None and self._given is None:
                graph = await asyncio.to_thread(pipewire.nodes)
                self.target = pipewire.resolve(graph, self.device)  # raises DeviceMissing
                self._command = pw_play(self.target)
            try:
                self._process = await asyncio.create_subprocess_exec(
                    *self._command, stdin=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL
                )
            except FileNotFoundError as error:
                raise RuntimeError(f"{self._command[0]} was not found: is PipeWire installed?") from error
        self._began, self._written = None, 0.0
        self._level = self.gain  # a new stream starts at the level asked for, with nothing to ramp from

    async def write(self, pcm: bytes) -> None:
        """Play ``pcm`` (16-bit mono, 24 kHz) after what was written before it, in pieces half a lead long."""
        piece = round(LEAD_SECONDS / 2 * SAMPLE_RATE) * 2
        for start in range(0, len(pcm), piece):
            await self._write_piece(pcm[start : start + piece])

    async def _write_piece(self, piece: bytes) -> None:
        if self._process is None:
            await self.open()
        now = self._clock()
        if self._began is None:
            self._began = now
        elif now > self._began + self._written:  # the audio ran out: a gap, then the clock starts again
            self.underruns += 1
            self.underrun_seconds += now - self._began - self._written
            self._began = now - self._written
        await self._until(self._began + self._written - LEAD_SECONDS)
        process = self._process
        assert process is not None and process.stdin is not None  # opened above, with stdin a pipe
        if self.gain != 1.0 or self._level != 1.0:
            piece = self._at_gain(piece)
        try:
            process.stdin.write(piece)
            await process.stdin.drain()
        except (BrokenPipeError, ConnectionResetError) as error:
            raise RuntimeError("The speaker's player stopped; is the output device still there?") from error
        if self.recording is not None:
            self.recording.played(piece, self._began + self._written)
        self._written += len(piece) / BYTES_PER_SECOND

    def _at_gain(self, piece: bytes) -> bytes:
        """``piece`` at `gain`, ramped to it from the level the last piece ended at."""
        samples = np.frombuffer(piece, "<i2").astype(np.float32)
        levels = np.full(len(samples), self.gain, np.float32)
        n = min(RAMP, len(samples))
        levels[:n] = np.linspace(self._level, self.gain, n, dtype=np.float32)
        self._level = self.gain
        return (samples * levels).astype("<i2").tobytes()

    @property
    def written_seconds(self) -> float:
        """How much has been written since the current stretch of audio began."""
        return self._written

    @property
    def quiet_after_stop(self) -> float:
        """Seconds after `stop` returns until the room is quiet, estimated: PipeWire's buffer, and
        `output_latency`."""
        return BUFFER_SECONDS + self.output_latency

    @property
    def played_seconds(self) -> float:
        """How much of what was written has been heard by now: by the clock, less `output_latency`."""
        if self._began is None:
            return 0.0
        return max(0.0, min(self._written, self._clock() - self._began - self.output_latency))

    async def finish(self) -> None:
        """Wait until everything written has been heard (by the clock, and `output_latency` after it)."""
        if self._began is not None:
            await self._until(self._began + self._written + self.output_latency)
        self._began, self._written = None, 0.0

    async def _until(self, when: float) -> None:
        """Wait until the clock reads ``when``: in short steps, reading it again after each."""
        while (left := when - self._clock()) > 0:
            await asyncio.sleep(min(left, CLOCK_STEP_SECONDS))

    async def stop(self) -> None:
        """Silence the speaker now: the player, and what it still held, are dropped; the next write reopens
        it."""
        if self.recording is not None:
            self.recording.silenced(self._clock())
        process, self._process = self._process, None
        self._began, self._written = None, 0.0
        if process is not None and process.returncode is None:
            process.kill()
            await process.wait()

    async def close(self) -> None:
        """Let what was written play, then close the player."""
        await self.finish()
        process, self._process = self._process, None
        if process is not None and process.returncode is None:
            if process.stdin is not None:
                process.stdin.close()
            try:
                await asyncio.wait_for(process.wait(), timeout=2.0)
            except TimeoutError:
                process.kill()
                await process.wait()


def silence(seconds: float) -> bytes:
    """``seconds`` of silence, as a speaker plays it: a pause."""
    return bytes(round(seconds * SAMPLE_RATE) * 2)


def default_speaker() -> PipeWireSpeaker:
    """The speaker to use: PipeWire's default output."""
    return PipeWireSpeaker()

"""The microphone: 16-bit mono PCM at 16 kHz, read from PipeWire as it is recorded.

Speech recognition and Silero VAD both want 16 kHz mono, so that is what is asked for; PipeWire converts
from whatever the device records. PipeWire shares a microphone, so other programs can listen at the same time.

A recording given as ``command`` ends, and `read` says so with b"". PipeWire's own recording never ends while
it is open, so if it does (the device was unplugged, or PipeWire restarted), `read` raises
`MicrophoneStopped`, and hearing can open it again.

A microphone given as a `pipewire.Device` is found by its card each time it is opened, so it is found again
after a re-plug; one that is not connected raises `pipewire.DeviceMissing` from `open`.
"""

import asyncio
from collections.abc import Sequence
from typing import TYPE_CHECKING

from .. import pipewire
from ..audio import HEARING_RATE as SAMPLE_RATE
from ..pipewire import Device

if TYPE_CHECKING:
    from ..recording import Recording

CHUNK_BYTES = 2 * SAMPLE_RATE * 32 // 1000  # 32 ms: one Silero window at a time, as it arrives
LATENCY = "30ms"


class MicrophoneStopped(Exception):
    """PipeWire's recording ended while the microphone was open."""


def pw_record(target: str | None = None) -> list[str]:
    """The ``pw-record`` command for raw 16 kHz mono PCM on stdout, from ``target`` or the default input."""
    command = ["pw-record", "--rate", str(SAMPLE_RATE), "--channels", "1", "--format", "s16"]
    command += ["--latency", LATENCY]
    if target:
        command += ["--target", target]
    return pipewire.guarded([*command, "-"])


class Microphone:
    """One PipeWire input, recording from `open` (or ``async with``) until `close`.

    ``target`` is a PipeWire node name, or a `Device` found by its card; with none, PipeWire's default input,
    found when it is opened (asking PipeWire takes a moment, so it is asked off the event loop, and making a
    microphone opens nothing). ``description`` is what to call it for people. ``command`` replaces
    ``pw-record``: anything that writes 16 kHz mono PCM to stdout, such as a test's recording.
    """

    def __init__(
        self, target: str | Device | None = None, description: str = "", command: Sequence[str] | None = None
    ) -> None:
        self.device = target if isinstance(target, Device) else None
        self.target = None if isinstance(target, Device) else target
        label = self.device.label if self.device is not None else self.target
        self.description = description or label or "the default microphone"
        self._given = list(command) if command is not None else None
        self._command = self._given
        self._live = command is None  # PipeWire's recording: it ends only if something went wrong
        self.recording: Recording | None = None  # set by a `Recording` while it records
        self._process: asyncio.subprocess.Process | None = None

    async def __aenter__(self) -> "Microphone":
        await self.open()
        return self

    async def __aexit__(self, *_) -> None:
        await self.close()

    async def open(self) -> None:
        if self._process is None:
            if self.device is not None and self._given is None:
                graph = await asyncio.to_thread(pipewire.nodes)
                self.target = pipewire.resolve(graph, self.device)  # raises DeviceMissing
                if self.device.is_default and self.description == self.device.label:
                    self.description = pipewire.description(graph, self.target)
                self._command = pw_record(self.target)
            elif self._command is None:
                if self.target is None:
                    await self._find_default()
                self._command = pw_record(self.target)
            try:
                self._process = await asyncio.create_subprocess_exec(
                    *self._command, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL
                )
            except FileNotFoundError as error:
                raise RuntimeError(f"{self._command[0]} was not found: is PipeWire installed?") from error

    async def _find_default(self) -> None:
        """PipeWire's default input, and what PipeWire calls it for people."""
        graph = await asyncio.to_thread(pipewire.nodes)
        self.target = pipewire.default_source(graph)
        if self.description == "the default microphone" and self.target:
            self.description = pipewire.description(graph, self.target)

    async def read(self) -> bytes:
        """The next piece of the recording, as it arrives; b"" when the recording has ended, or the microphone
        was closed. Raises `MicrophoneStopped` if PipeWire's recording ended by itself."""
        process = self._process
        if process is None or process.stdout is None:
            raise RuntimeError("Open the microphone first: async with microphone: ...")
        pcm = await process.stdout.read(CHUNK_BYTES)
        if not pcm and self._live and self._process is process:  # not closed by `close`
            raise MicrophoneStopped(f"The recording from {self.description} stopped; is it still connected?")
        if pcm and self.recording is not None:
            self.recording.heard(pcm)
        return pcm

    async def close(self) -> None:
        process, self._process = self._process, None
        if process is not None and process.returncode is None:
            process.kill()
            await process.wait()


def default_microphone() -> Microphone:
    """PipeWire's default input, found and named as PipeWire names it each time it is opened: after a
    re-plug, the same device under its new node."""
    return Microphone(pipewire.default_device(pipewire.INPUT))

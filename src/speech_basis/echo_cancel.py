"""Echo cancellation: the speaker's own sound taken out of what the microphone hears.

With a loudspeaker, the microphone hears everything the speaker plays. Speech recognition cannot tell that
sound from a person's, so a spoken application hears itself, answers itself, and cannot be talked over.
An acoustic echo canceller (AEC) knows what was played, because the speaker's audio passes through it, and
subtracts its echo from the microphone's signal. What is left is the room: the person.

PipeWire has one built in: its echo-cancel module with the WebRTC canceller. It makes four nodes: a processed
microphone (``<name>.source``) and a speaker (``<name>.sink``) for the application, and two streams joining
them to the physical devices (``<name>.capture`` from the microphone, ``<name>.playback`` to the speaker).
`EchoCancellation` loads the module for as long as it is open, in a ``pw-cli`` process of its own, and checks
that all four exist and are linked before anything is heard or played. Closing it unloads the module and the
four nodes go. Default devices and PipeWire's configuration are never changed. If the canceller does not come
up, it says so: it never quietly falls back to the raw microphone.

Echo cancellation is unverified until it is heard working: a test that the nodes exist is not a test that
echo is gone. A headset needs none (its microphone cannot hear its earpiece): see `on_one_device`.

The microphone and the speaker may be given by their cards (`pipewire.Device`). While it is open, the
canceller looks at PipeWire's graph every `WATCH_SECONDS`: a device unplugged is reported to
``on_change``, and when it comes back, under whatever node name it has now, the module is loaded again joined
to it. Its own nodes keep their names, so hearing and speaking through them see only a short gap.
"""

import asyncio
import json
import os
import time
from collections.abc import Callable
from typing import Any

from . import pipewire
from .hearing.microphone import Microphone
from .pipewire import Device
from .speaking.speaker import PipeWireSpeaker

READY_SECONDS = 8.0  # how long the canceller may take to appear and link
GONE_SECONDS = 5.0
WATCH_SECONDS = 2.0  # how often an open canceller looks for its devices


class EchoCancellationError(RuntimeError):
    """The echo canceller could not be set up, or did not come up linked. The message says why."""


def module_args(name: str, microphone: str, speaker: str) -> dict:
    """The echo-cancel module's arguments: WebRTC at 48 kHz mono, joined to exactly these two devices."""
    args: dict[str, Any] = {
        "library.name": "aec/libspa-aec-webrtc",
        "monitor.mode": False,
        "audio.rate": 48000,
        "audio.channels": 1,
        "audio.position": ["MONO"],
        "node.group": name,
        "node.link-group": name,
    }
    for role in ("capture", "source", "sink", "playback"):
        props: dict[str, Any] = {"node.name": f"{name}.{role}"}
        if role in ("capture", "playback"):
            props["target.object"] = microphone if role == "capture" else speaker
            props["node.dont-fallback"] = True  # never some other device
            props["node.dont-reconnect"] = True
        args[f"{role}.props"] = props
    return args


def problem(graph: list[Any], name: str, microphone: str, speaker: str) -> str:
    """What is not yet right with the canceller in ``graph``; "" when all four nodes exist and are linked."""
    by_name = {pipewire.props(node).get("node.name"): node for node in graph}
    for wanted in (
        microphone,
        speaker,
        *(f"{name}.{role}" for role in ("capture", "source", "sink", "playback")),
    ):
        if wanted not in by_name:
            return f"no PipeWire node {wanted}"
    ids = {key: by_name[key]["id"] for key in (microphone, speaker, f"{name}.capture", f"{name}.playback")}
    if not _linked(graph, ids[microphone], ids[f"{name}.capture"], "in"):
        return f"{name}.capture is not linked to the microphone"
    if not _linked(graph, ids[f"{name}.playback"], ids[speaker], "out"):
        return f"{name}.playback is not linked to the speaker"
    return ""


def _linked(graph: list[Any], output: int, input: int, direction: str) -> bool:
    """Whether every port on the canceller's side is linked to (or from) the physical device, and no other."""
    side = input if direction == "in" else output
    ports = {
        item["id"]
        for item in graph
        if str(item.get("type", "")).endswith(":Port")
        and str(pipewire.props(item).get("node.id")) == str(side)
        and pipewire.props(item).get("port.direction") == direction
    }
    linked = set()
    for item in graph:
        info = item.get("info") or {} if str(item.get("type", "")).endswith(":Link") else None
        if not info or info.get("state") not in ("active", "paused"):
            continue
        ours = (
            info.get("input-node-id") == input if direction == "in" else info.get("output-node-id") == output
        )
        if not ours:
            continue
        if (info.get("output-node-id"), info.get("input-node-id")) != (output, input):
            return False  # linked to some other device
        linked.add(info.get("input-port-id") if direction == "in" else info.get("output-port-id"))
    return bool(ports) and ports <= linked


def _device(graph: list[Any], wanted: str | Device | None, media_class: str) -> str | None:
    """The node ``wanted`` names exactly, or the first whose name or description contains it, or the node a
    `Device` has now; None if not asked. Raises if nothing matches, rather than choosing some other device:
    `pipewire.DeviceMissing` for a `Device`."""
    if isinstance(wanted, Device):
        return pipewire.resolve(graph, wanted)
    if not wanted:
        return None
    if any(pipewire.props(node).get("node.name") == wanted for node in graph):
        return wanted
    found = pipewire.find(graph, wanted, media_class)
    if found is None:
        kind = "microphone" if media_class == "Audio/Source" else "speaker"
        raise EchoCancellationError(f"No {kind} matches “{wanted}”; `wpctl status` lists them.")
    return found


def on_one_device(graph: list[Any], *names: str | None) -> bool:
    """Whether the PipeWire nodes ``names`` (a microphone and a speaker) all belong to one audio device: a
    headset, which cannot hear its own output, or a speakerphone that cancels it itself."""
    devices = {}
    for node in graph:
        props = pipewire.props(node)
        if props.get("node.name") and props.get("device.id") is not None:
            devices[str(props["node.name"])] = props["device.id"]
    found = [devices.get(name) for name in names if name]
    return len(found) == len(names) and None not in found and len(set(found)) == 1


class EchoCancellation:
    """PipeWire's echo canceller between one microphone and one speaker, for as long as it is open.

    ``microphone`` and ``speaker`` are PipeWire node names, part of a device's name as `wpctl status` shows
    it ("shure", "displayport"), or `Device`s: by default, PipeWire's default input and output. Use it as an
    async context manager; then `microphone()` and `speaker()` are the devices to hear and speak through.
    ``on_change`` hears, in words, a device gone and the canceller joined to it again.
    """

    def __init__(
        self,
        microphone: str | Device | None = None,
        speaker: str | Device | None = None,
        on_change: Callable[[str], None] | None = None,
    ) -> None:
        self._wanted = microphone, speaker  # found in PipeWire's graph on entering: making this opens nothing
        self._on_change = on_change
        self._watching: asyncio.Task | None = None
        self.physical_microphone: str | None = None
        self.physical_speaker: str | None = None
        self.name = f"speech_basis.aec.{os.getpid()}"  # its own, so it never meets another's nodes
        self._descriptions: dict[str | None, str] = {}
        self._process: asyncio.subprocess.Process | None = None

    def _choose(self, graph: list[Any]) -> tuple[str, str]:
        """The devices asked for, or PipeWire's defaults; an error, rather than some other device."""
        microphone, speaker = self._wanted
        self.physical_microphone = _device(graph, microphone, "Audio/Source") or pipewire.default_source(
            graph
        )
        self.physical_speaker = _device(graph, speaker, "Audio/Sink") or pipewire.default_sink(graph)
        self._descriptions = {node: pipewire.description(graph, node) for node in self.devices}
        if not self.physical_microphone or not self.physical_speaker:
            raise EchoCancellationError(
                "Echo cancellation needs a microphone and a speaker; PipeWire has none."
            )
        return self.physical_microphone, self.physical_speaker

    @property
    def devices(self) -> tuple[str | None, str | None]:
        return self.physical_microphone, self.physical_speaker

    def microphone(self) -> Microphone:
        """The microphone with the speaker's echo taken out."""
        heard = self._descriptions.get(self.physical_microphone, "")
        return Microphone(f"{self.name}.source", f"{heard}, with echo cancellation")

    def speaker(self) -> PipeWireSpeaker:
        """The speaker, played through the canceller so it knows what to take out."""
        return PipeWireSpeaker(f"{self.name}.sink")

    async def __aenter__(self) -> "EchoCancellation":
        await self._load()
        self._watching = asyncio.create_task(self._watch())
        return self

    async def _load(self) -> None:
        microphone, speaker = self._choose(await asyncio.to_thread(pipewire.nodes))
        arguments = json.dumps(module_args(self.name, microphone, speaker))
        command = f"load-module libpipewire-module-echo-cancel {arguments}\n"
        try:
            process = await asyncio.create_subprocess_exec(
                *pipewire.guarded(["pw-cli"]),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
        except FileNotFoundError as error:
            raise EchoCancellationError("pw-cli was not found: is PipeWire installed?") from error
        self._process = process
        assert process.stdin is not None  # asked for as a pipe
        process.stdin.write(command.encode())  # stdin stays open: closing it would end pw-cli
        await process.stdin.drain()
        try:
            await self._wait_ready(process, microphone, speaker)
        except BaseException as error:
            await self._unload(type(error))
            raise

    async def _watch(self) -> None:
        """Look for the devices every `WATCH_SECONDS`; when one has gone, wait for it, then load again."""
        while True:
            await asyncio.sleep(WATCH_SECONDS)
            graph = await asyncio.to_thread(pipewire.nodes)
            gone = [
                self._descriptions.get(node) or str(node)
                for node in self.devices
                if not any(pipewire.props(item).get("node.name") == node for item in graph)
            ]
            if not gone:
                continue
            self._tell(f"{' and '.join(gone)} went away; echo cancellation waits for it.")
            await self._unload(None)
            while True:
                try:
                    await self._load()
                    break
                except (pipewire.DeviceMissing, EchoCancellationError):
                    await asyncio.sleep(WATCH_SECONDS)
            self._tell(
                f"Echo cancellation is joined to {' and '.join(map(str, self._descriptions.values()))}."
            )

    def _tell(self, message: str) -> None:
        if self._on_change is not None:
            self._on_change(message)

    async def _wait_ready(self, process: asyncio.subprocess.Process, microphone: str, speaker: str) -> None:
        deadline, why = time.monotonic() + READY_SECONDS, "it did not start"
        while time.monotonic() < deadline:
            if process.returncode is not None:
                raise EchoCancellationError("pw-cli stopped while loading the echo canceller.")
            why = problem(await asyncio.to_thread(pipewire.nodes), self.name, microphone, speaker)
            if not why:
                return
            await asyncio.sleep(0.2)
        raise EchoCancellationError(
            f"The echo canceller did not come up within {READY_SECONDS:.0f} s: {why}."
        )

    async def __aexit__(self, failing: type[BaseException] | None = None, *_) -> None:
        """Unload the canceller, and check its nodes are gone; that check is not reported over an error
        already on its way out (``failing``), which matters more."""
        watching, self._watching = self._watching, None
        if watching is not None:
            watching.cancel()
            await asyncio.gather(watching, return_exceptions=True)
        await self._unload(failing)

    async def _unload(self, failing: type[BaseException] | None) -> None:
        process, self._process = self._process, None
        if process is None:
            return
        if process.returncode is None:
            process.terminate()  # the module belongs to pw-cli's own context: it goes with it
            try:
                await asyncio.wait_for(process.wait(), timeout=3)
            except TimeoutError:
                process.kill()
                await process.wait()
        deadline = time.monotonic() + GONE_SECONDS
        while time.monotonic() < deadline:
            graph = await asyncio.to_thread(pipewire.nodes)
            if not any(
                str(pipewire.props(node).get("node.name", "")).startswith(self.name + ".") for node in graph
            ):
                return
            await asyncio.sleep(0.2)
        if failing is None:
            raise EchoCancellationError(
                f"The echo canceller's nodes ({self.name}.*) are still there after closing."
            )

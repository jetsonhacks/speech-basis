"""PipeWire: the Linux audio server that carries the microphone and the speaker, and which devices to use.

The library reads and writes audio through PipeWire's own command-line tools, ``pw-record`` and ``pw-play``,
one process each, with raw PCM on a pipe. Which devices exist, and which are the defaults, comes from
``pw-dump``, which lists PipeWire's whole graph as JSON.

A device is known by its card, not by its node. PipeWire names each sound card once
(``alsa_card.usb-Apple__Inc._EarPods_F1659DCWJ5-00``; a USB card's name carries its serial number, so
another port does not change it), and gives it a node for each way sound goes. A node's name is less steady:
a device plugged back in before its old node is gone comes back as ``….mono-fallback.2``. So a `Device` is the
card, the direction and the node's name with any ``.N`` taken off, and it is found in the graph as it is now
each time it is opened (`node_for`): a re-plug does not lose it, and a device that is not there is reported
missing (`DeviceMissing`), never replaced by another.
"""

import json
import re
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

INPUT, OUTPUT = "input", "output"
_CLASSES = {INPUT: "Audio/Source", OUTPUT: "Audio/Sink"}
_RENUMBERED = re.compile(r"\.\d+$")  # the ".2" PipeWire adds to a node that came back before its old one went


class DeviceMissing(RuntimeError):
    """A device asked for is not connected now. The message names it as people know it."""


@dataclass(frozen=True)
class Device:
    """A microphone or a speaker, known by its card: plain data an application can save and use again.

    ``card`` is the card's ``device.name``; ``direction`` is `INPUT` or `OUTPUT`; ``node`` is its node's name
    without any ``.N``, which tells apart a card's several nodes one way (HDMI 1, 2, ...); ``label`` is what
    to call it for people ("EarPods Mono"). A device with no ``card`` is PipeWire's default that way.
    """

    card: str
    direction: str
    node: str = ""
    label: str = ""

    @property
    def is_default(self) -> bool:
        return not self.card


def default_device(direction: str) -> Device:
    """PipeWire's default input or output, found afresh each time it is opened."""
    return Device("", direction, label=f"the default {'microphone' if direction == INPUT else 'speaker'}")


def base_name(node_name: str) -> str:
    """``node_name`` without the ``.N`` a re-plug adds: "….mono-fallback.2" is "….mono-fallback"."""
    return _RENUMBERED.sub("", node_name)


ORPHAN_GUARD = ("setpriv", "--pdeathsig", "KILL", "--")  # the kernel kills it when this program dies


def guarded(command: Sequence[str]) -> list[str]:
    """``command``, made to end with this program however this program ends, where setpriv is available.

    A crash or a kill skips this program's own cleanup, and an orphaned PipeWire client would go on holding
    the microphone, or playing it.
    """
    return [*ORPHAN_GUARD, *command] if shutil.which(ORPHAN_GUARD[0]) else list(command)


def nodes() -> list[Any]:
    """PipeWire's graph, as ``pw-dump`` gives it; empty if it cannot be read."""
    try:
        reply = subprocess.run(["pw-dump"], capture_output=True, timeout=5, check=True)
        found = json.loads(reply.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        return []
    return found if isinstance(found, list) else []


def props(node: Any) -> dict:
    """A node's properties from ``pw-dump`` (its node.name, media.class and so on); empty if it has none."""
    return ((node.get("info") or {}).get("props") or {}) if isinstance(node, dict) else {}


def _default(graph: list[Any], key: str) -> str | None:
    for node in graph:
        if isinstance(node, dict) and node.get("type") == "PipeWire:Interface:Metadata":
            for entry in node.get("metadata") or ():
                value = entry.get("value") if isinstance(entry, dict) else None
                if entry.get("key") == key and isinstance(value, dict) and value.get("name"):
                    return str(value["name"])
    return None


def _named(graph: list[Any], media_class: str) -> list[str]:
    return [str(props(node)["node.name"]) for node in graph if props(node).get("media.class") == media_class]


def _default_node(graph: list[Any], direction: str) -> str | None:
    """The node PipeWire's default names now, matched by its base name, so a stale ".2" still finds it. With
    no default set, the first node that way; a default that names nothing there is None, not another
    device."""
    names = _named(graph, _CLASSES[direction])
    chosen = _default(graph, f"default.audio.{'source' if direction == INPUT else 'sink'}")
    if chosen is None:
        return next(iter(names), None)
    if chosen in names:
        return chosen
    return next((name for name in names if base_name(name) == base_name(chosen)), None)


def default_source(graph: list[Any]) -> str | None:
    """The node.name of PipeWire's default input (the first input if none is set); None if it is missing."""
    return _default_node(graph, INPUT)


def default_sink(graph: list[Any]) -> str | None:
    """The node.name of PipeWire's default output (the first output if none is set); None if it is missing."""
    return _default_node(graph, OUTPUT)


def _cards(graph: list[Any]) -> dict[Any, str]:
    """Each card's id in the graph, to its ``device.name``."""
    return {
        node.get("id"): str(props(node).get("device.name"))
        for node in graph
        if isinstance(node, dict)
        and node.get("type") == "PipeWire:Interface:Device"
        and props(node).get("device.name")
    }


def devices(graph: list[Any], direction: str) -> list[Device]:
    """The microphones (`INPUT`) or speakers (`OUTPUT`) of the sound cards connected now, as `Device`s."""
    cards, found = _cards(graph), []
    for node in graph:
        node_props = props(node)
        card = cards.get(node_props.get("device.id"))
        if card and node_props.get("media.class") == _CLASSES[direction]:
            name = str(node_props.get("node.name", ""))
            found.append(Device(card, direction, base_name(name), description(graph, name)))
    return found


def node_for(graph: list[Any], device: Device) -> str | None:
    """The node.name ``device`` has in ``graph`` now; None if it is not connected."""
    if device.is_default:
        return _default_node(graph, device.direction)
    cards = _cards(graph)
    for node in graph:
        node_props = props(node)
        if node_props.get("media.class") != _CLASSES[device.direction]:
            continue
        name = str(node_props.get("node.name", ""))
        if cards.get(node_props.get("device.id")) == device.card and (
            not device.node or base_name(name) == device.node
        ):
            return name
    return None


def resolve(graph: list[Any], device: Device) -> str:
    """The node.name ``device`` has now; raises `DeviceMissing`, naming it, if it is not connected."""
    name = node_for(graph, device)
    if name is None:
        raise DeviceMissing(f"{device.label or device.card or 'The default device'} is not connected.")
    return name


def find(graph: list[Any], wanted: str, media_class: str) -> str | None:
    """The node.name of the first ``media_class`` node ("Audio/Source" or "Audio/Sink") whose name or
    description contains ``wanted``, in any case: "built-in" finds "Built-in Audio Analog Stereo"."""
    for node in graph:
        node_props = props(node)
        if node_props.get("media.class") != media_class:
            continue
        name, text = str(node_props.get("node.name", "")), str(node_props.get("node.description", ""))
        if wanted.lower() in name.lower() or wanted.lower() in text.lower():
            return name
    return None


def description(graph: list[Any], name: str | None) -> str:
    """What PipeWire calls the node ``name`` for people ("EarPods Digital Stereo"); the name, if none."""
    for node in graph:
        node_props = props(node)
        if node_props.get("node.name") == name:
            return str(node_props.get("node.description") or name)
    return str(name or "")

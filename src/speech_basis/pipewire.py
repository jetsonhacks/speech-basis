"""PipeWire: the Linux audio server that carries the microphone and the speaker, and which devices to use.

The library reads and writes audio through PipeWire's own command-line tools, ``pw-record`` and ``pw-play``,
one process each, with raw PCM on a pipe. Which devices exist, and which are the defaults, comes from
``pw-dump``, which lists PipeWire's whole graph as JSON.
"""

import json
import shutil
import subprocess
from collections.abc import Sequence
from typing import Any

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


def default_source(graph: list[Any]) -> str | None:
    """The node.name of PipeWire's default input, or of the first input if there is no default."""
    sources = _named(graph, "Audio/Source")
    chosen = _default(graph, "default.audio.source")
    return chosen if chosen in sources else next(iter(sources), None)


def default_sink(graph: list[Any]) -> str | None:
    """The node.name of PipeWire's default output, or of the first output if there is no default."""
    sinks = _named(graph, "Audio/Sink")
    chosen = _default(graph, "default.audio.sink")
    return chosen if chosen in sinks else next(iter(sinks), None)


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

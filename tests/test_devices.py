"""Devices by their card: found again after a re-plug, the default read afresh, a missing one reported.

`fixtures/pw_dump_thor.json` is `pw-dump` on a Jetson Thor, 2026-12-04, with the Reachy Mini's audio and the
EarPods plugged in, cut to the cards, their sound nodes and the defaults. Its configured default input still
names the EarPods' microphone as ".2", from an earlier re-plug.
"""

import asyncio
import copy
import json
import sys
from pathlib import Path

import pytest

from speech_basis import echo_cancel, pipewire
from speech_basis.hearing import hearing as hearing_module
from speech_basis.hearing import microphone as microphone_module
from speech_basis.hearing.health import MISSING, OK
from speech_basis.hearing.hearing import Hearing
from speech_basis.hearing.microphone import Microphone
from speech_basis.pipewire import INPUT, OUTPUT, Device, DeviceMissing
from speech_basis.speaking.speaker import PipeWireSpeaker

THOR = json.loads((Path(__file__).parent / "fixtures" / "pw_dump_thor.json").read_text())
EARPODS = "alsa_card.usb-Apple__Inc._EarPods_F1659DCWJ5-00"
EARPODS_MIC = "alsa_input.usb-Apple__Inc._EarPods_F1659DCWJ5-00.mono-fallback"


def renamed(graph, old, new):
    """``graph`` with the node ``old`` called ``new``: a device back under another name."""
    graph = copy.deepcopy(graph)
    for item in graph:
        if pipewire.props(item).get("node.name") == old:
            item["info"]["props"]["node.name"] = new
    return graph


def without_card(graph, card):
    """``graph`` with ``card`` unplugged: the card and its nodes gone."""
    ids = {item["id"] for item in graph if pipewire.props(item).get("device.name") == card}
    return [
        item
        for item in graph
        if item.get("id") not in ids and pipewire.props(item).get("device.id") not in ids
    ]


def test_the_cards_microphones_and_speakers_are_listed_with_their_labels():
    microphones = {device.label: device for device in pipewire.devices(THOR, INPUT)}
    assert set(microphones) == {
        "Built-in Audio Analog Stereo",
        "EarPods Mono",
        "Reachy Mini Audio Analog Stereo",
    }
    assert microphones["EarPods Mono"] == Device(EARPODS, INPUT, EARPODS_MIC, "EarPods Mono")
    speakers = [device.label for device in pipewire.devices(THOR, OUTPUT)]
    assert "Built-in Audio HDMI / DisplayPort 1 Output" in speakers and "EarPods Analog Stereo" in speakers


def test_two_cards_described_alike_are_two_devices():
    speakers = [d for d in pipewire.devices(THOR, OUTPUT) if d.label.startswith("Built-in Audio")]
    assert len({d.card for d in speakers}) == 2
    assert {pipewire.node_for(THOR, d) for d in speakers} == {
        "alsa_output.platform-sound.analog-stereo",
        "alsa_output.platform-88090b0000.hda.HiFi__hw_HDA_3__sink",
    }


def test_a_device_is_found_again_after_a_re_plug_renames_its_node():
    earpods = Device(EARPODS, INPUT, EARPODS_MIC, "EarPods Mono")
    replugged = renamed(THOR, EARPODS_MIC, EARPODS_MIC + ".2")
    assert pipewire.node_for(replugged, earpods) == EARPODS_MIC + ".2"


def test_a_stale_default_finds_its_device_by_its_base_name():
    """The configured default names ".2", which is not there: the default is the same microphone."""
    stale = copy.deepcopy(THOR)
    for item in stale:
        for entry in item.get("metadata") or ():
            if entry["key"] == "default.audio.source":
                entry["value"] = {"name": EARPODS_MIC + ".2"}
    assert pipewire.default_source(stale) == EARPODS_MIC
    assert pipewire.node_for(stale, pipewire.default_device(INPUT)) == EARPODS_MIC


def test_a_missing_device_is_reported_by_name_and_nothing_else_is_used():
    unplugged = without_card(THOR, EARPODS)
    earpods = Device(EARPODS, INPUT, EARPODS_MIC, "EarPods Mono")
    assert pipewire.node_for(unplugged, earpods) is None
    with pytest.raises(DeviceMissing, match="EarPods Mono is not connected"):
        pipewire.resolve(unplugged, earpods)
    assert pipewire.default_source(unplugged) is None  # the default named the EarPods: missing, not replaced


def test_a_device_is_plain_data_to_save():
    earpods = Device(EARPODS, INPUT, EARPODS_MIC, "EarPods Mono")
    assert Device(**json.loads(json.dumps(earpods.__dict__))) == earpods


async def test_a_speaker_whose_device_is_missing_raises_naming_it(monkeypatch):
    monkeypatch.setattr(pipewire, "nodes", lambda: without_card(THOR, EARPODS))
    speaker = PipeWireSpeaker(Device(EARPODS, OUTPUT, "x", "EarPods Analog Stereo"))
    with pytest.raises(DeviceMissing, match="EarPods Analog Stereo"):
        await speaker.open()


async def test_a_microphone_is_opened_on_its_card_s_node_as_it_is_now(monkeypatch):
    monkeypatch.setattr(pipewire, "nodes", lambda: renamed(THOR, EARPODS_MIC, EARPODS_MIC + ".2"))
    opened = []
    monkeypatch.setattr(
        microphone_module, "pw_record", lambda target: opened.append(target) or [sys.executable, "-c", "pass"]
    )
    microphone = Microphone(Device(EARPODS, INPUT, EARPODS_MIC, "EarPods Mono"))
    await microphone.open()
    await microphone.close()
    assert opened == [EARPODS_MIC + ".2"] and microphone.description == "EarPods Mono"


class FakeASR:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        pass


class FakeVAD:
    def segmenter(self):
        return FakeSegmenter()


class FakeSegmenter:
    speaking = False

    def feed(self, pcm):
        return []


async def test_hearing_waits_for_a_missing_microphone_and_goes_on_when_it_is_back(monkeypatch):
    graphs = [without_card(THOR, EARPODS)]
    monkeypatch.setattr(pipewire, "nodes", lambda: graphs[-1])
    monkeypatch.setattr(hearing_module, "MISSING_RETRY_SECONDS", 0.01)
    quiet = [sys.executable, "-c", "import sys, time; sys.stdout.buffer.write(bytes(1024)); time.sleep(5)"]
    monkeypatch.setattr(microphone_module, "pw_record", lambda target: quiet)
    told = []
    microphone = Microphone(Device(EARPODS, INPUT, EARPODS_MIC, "EarPods Mono"))
    hearing = Hearing(microphone, FakeVAD(), FakeASR(), on_health=lambda *said: told.append(said))  # type: ignore[arg-type]
    async with hearing:
        await asyncio.sleep(0.05)
        assert told == [(MISSING, "EarPods Mono is not connected.")]
        graphs.append(THOR)  # plugged back in
        for _ in range(100):
            if told[-1][0] == OK:
                break
            await asyncio.sleep(0.02)
        assert told[-1] == (OK, "EarPods Mono is back") and microphone.target == EARPODS_MIC


def test_a_canceller_is_joined_to_a_device_by_its_card():
    graph = renamed(THOR, EARPODS_MIC, EARPODS_MIC + ".2")
    earpods = Device(EARPODS, INPUT, EARPODS_MIC, "EarPods Mono")
    assert echo_cancel._device(graph, earpods, "Audio/Source") == EARPODS_MIC + ".2"
    with pytest.raises(DeviceMissing):
        echo_cancel._device(without_card(THOR, EARPODS), earpods, "Audio/Source")

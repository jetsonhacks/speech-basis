"""Echo cancellation is ready only when all four of its nodes exist and are linked to the chosen devices."""

from speech_basis import pipewire
from speech_basis.echo_cancel import module_args, on_one_device, problem

MIC, SPEAKER, NAME = "alsa_input.room-mic", "alsa_output.loudspeaker", "speech_basis.aec.1"


def node(id, name, media_class, device=None, description=""):
    props = {"node.name": name, "media.class": media_class, "node.description": description}
    if device is not None:
        props["device.id"] = device
    return {"id": id, "type": "PipeWire:Interface:Node", "info": {"props": props}}


def port(id, node_id, direction):
    props = {"node.id": node_id, "port.direction": direction}
    return {"id": id, "type": "PipeWire:Interface:Port", "info": {"props": props}}


def link(output_node, output_port, input_node, input_port, state="active"):
    info = {
        "output-node-id": output_node,
        "output-port-id": output_port,
        "input-node-id": input_node,
        "input-port-id": input_port,
        "state": state,
    }
    return {"type": "PipeWire:Interface:Link", "info": info}


def graph(capture_from=1, playback_to=2):
    return [
        node(1, MIC, "Audio/Source", device=10, description="Room Microphone"),
        node(2, SPEAKER, "Audio/Sink", device=20, description="Built-in Loudspeaker"),
        node(9, "other.sink", "Audio/Sink", device=30),
        node(3, f"{NAME}.capture", "Stream/Input/Audio"),
        node(4, f"{NAME}.source", "Audio/Source"),
        node(5, f"{NAME}.sink", "Audio/Sink"),
        node(6, f"{NAME}.playback", "Stream/Output/Audio"),
        port(31, 3, "in"),
        port(61, 6, "out"),
        link(capture_from, 11, 3, 31),
        link(6, 61, playback_to, 21),
    ]


def test_the_module_is_joined_to_exactly_the_chosen_devices():
    args = module_args(NAME, MIC, SPEAKER)
    assert args["library.name"] == "aec/libspa-aec-webrtc"
    assert args["capture.props"] == {
        "node.name": f"{NAME}.capture",
        "target.object": MIC,
        "node.dont-fallback": True,
        "node.dont-reconnect": True,
    }
    assert args["playback.props"]["target.object"] == SPEAKER
    assert args["source.props"] == {"node.name": f"{NAME}.source"}


def test_a_linked_canceller_is_ready():
    assert problem(graph(), NAME, MIC, SPEAKER) == ""


def test_what_is_missing_or_wrongly_linked_is_named():
    assert problem(graph()[:4], NAME, MIC, SPEAKER) == f"no PipeWire node {NAME}.source"
    unlinked = [item for item in graph() if item.get("type") != "PipeWire:Interface:Link"]
    assert problem(unlinked, NAME, MIC, SPEAKER) == f"{NAME}.capture is not linked to the microphone"
    elsewhere = graph(playback_to=9)  # playing to another speaker: the canceller would hear the wrong one
    assert problem(elsewhere, NAME, MIC, SPEAKER) == f"{NAME}.playback is not linked to the speaker"


def test_a_headset_is_one_device_and_a_room_is_not():
    headset = [node(1, "mic", "Audio/Source", device=7), node(2, "ear", "Audio/Sink", device=7)]
    assert on_one_device(headset, "mic", "ear")
    assert not on_one_device(graph(), MIC, SPEAKER)
    assert not on_one_device(headset, "mic", "missing")


def test_devices_are_found_by_part_of_their_name():
    assert pipewire.find(graph(), "loudspeaker", "Audio/Sink") == SPEAKER
    assert pipewire.find(graph(), "ROOM", "Audio/Source") == MIC
    assert pipewire.find(graph(), "room", "Audio/Sink") is None


def test_a_device_is_chosen_by_its_name_or_part_of_it_and_never_guessed():
    import pytest

    from speech_basis.echo_cancel import EchoCancellationError, _device

    assert _device(graph(), MIC, "Audio/Source") == MIC
    assert _device(graph(), "loudspeaker", "Audio/Sink") == SPEAKER
    assert _device(graph(), None, "Audio/Sink") is None  # not asked: PipeWire's default is used
    with pytest.raises(EchoCancellationError, match="No speaker matches “headphones”"):
        _device(graph(), "headphones", "Audio/Sink")


def test_making_a_canceller_or_a_default_microphone_asks_pipewire_nothing(monkeypatch):
    from speech_basis.echo_cancel import EchoCancellation
    from speech_basis.hearing.microphone import default_microphone

    asked = []
    monkeypatch.setattr(pipewire, "nodes", lambda: asked.append(1) or [])
    EchoCancellation("room"), default_microphone()
    assert asked == []  # pw-dump takes a moment: it is asked when they are opened, off the event loop


async def test_the_default_microphone_is_found_and_named_when_it_is_opened(monkeypatch):
    import sys

    from speech_basis.hearing import microphone as module

    monkeypatch.setattr(pipewire, "nodes", lambda: graph())
    monkeypatch.setattr(module, "pw_record", lambda target: [sys.executable, "-c", "pass"])
    microphone = module.default_microphone()
    assert microphone.description == "the default microphone"
    async with microphone:
        assert (microphone.target, microphone.description) == (MIC, "Room Microphone")


async def test_a_canceller_that_will_not_go_does_not_hide_the_error_that_closed_it(monkeypatch):
    import pytest

    from speech_basis import echo_cancel
    from speech_basis.echo_cancel import EchoCancellation, EchoCancellationError

    class Ended:  # pw-cli, already gone
        returncode = 0

    monkeypatch.setattr(echo_cancel, "GONE_SECONDS", 0.05)
    lingering = [node(5, "speech_basis.aec.1.sink", "Audio/Sink")]
    monkeypatch.setattr(pipewire, "nodes", lambda: lingering)
    aec = EchoCancellation()
    aec.name = "speech_basis.aec.1"
    aec._process = Ended()
    await aec.__aexit__(KeyboardInterrupt, KeyboardInterrupt(), None)  # nothing raised over the interrupt
    aec._process = Ended()
    with pytest.raises(EchoCancellationError, match="still there"):
        await aec.__aexit__(None, None, None)

"""Echo cancellation on this machine's PipeWire: it comes up linked, carries audio both ways, and leaves
nothing behind. Only silence is played. This shows the route works, not that echo is gone: that is heard."""

import pytest

from speech_basis import pipewire
from speech_basis.echo_cancel import EchoCancellation

pytestmark = pytest.mark.device


def ours(name: str) -> list:
    return [
        node for node in pipewire.nodes() if str(pipewire.props(node).get("node.name", "")).startswith(name)
    ]


async def test_the_canceller_comes_up_carries_audio_and_goes():
    aec = EchoCancellation()
    async with aec:
        assert len(ours(aec.name + ".")) == 4
        async with aec.speaker() as speaker, aec.microphone() as microphone:
            await speaker.write(bytes(24000))  # half a second of silence through its speaker
            recorded = 0
            while recorded < 16000:  # half a second from its processed microphone
                recorded += len(await microphone.read())
            await speaker.finish()
    assert ours(aec.name + ".") == []

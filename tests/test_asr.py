"""The Parakeet client sends a WAV and reads back the text and its timings; failures say what to do."""

import io
import wave

import httpx
import pytest

from speech_basis.hearing.asr import ASRError, ParakeetASR
from speech_basis.hearing.microphone import Microphone, pw_record


def asr_with(handler) -> ParakeetASR:
    asr = ParakeetASR()
    asr._client = httpx.AsyncClient(base_url=asr.server.url, transport=httpx.MockTransport(handler))
    return asr


async def test_the_utterance_is_sent_as_a_16_khz_wav_and_the_text_comes_back():
    sent = []

    def handler(request):
        with wave.open(io.BytesIO(request.content)) as wav:
            sent.append((wav.getframerate(), wav.getnchannels(), wav.getnframes()))
        body = {"text": " What time is it? ", "ms": 42, "model": "parakeet-tdt-0.6b-v2", "level_db": -20.5}
        return httpx.Response(200, json=body)

    heard = await asr_with(handler).transcribe(bytes(2 * 16000))
    assert sent == [(16000, 1, 16000)]
    assert (heard.text, heard.model_ms, heard.model, heard.level_db) == (
        "What time is it?",
        42.0,
        "parakeet-tdt-0.6b-v2",
        -20.5,
    )


async def test_failures_say_what_happened():
    with pytest.raises(ASRError, match="rejected the recording"):
        await asr_with(lambda request: httpx.Response(422, json={"detail": "bad"})).transcribe(b"")
    with pytest.raises(ASRError, match="cannot read"):
        await asr_with(lambda request: httpx.Response(200, json={"words": []})).transcribe(b"")

    def down(request):
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(ASRError, match="Parakeet is not reachable .* setups/local.sh start"):
        await asr_with(down).transcribe(b"")


def test_the_recorder_is_pw_record_at_16_khz_and_ends_with_this_program():
    command = pw_record("alsa_input.usb-mic")
    assert command[:4] == ["setpriv", "--pdeathsig", "KILL", "--"]
    assert command[4:] == [
        "pw-record",
        "--rate",
        "16000",
        "--channels",
        "1",
        "--format",
        "s16",
        "--latency",
        "30ms",
        "--target",
        "alsa_input.usb-mic",
        "-",
    ]


async def test_the_microphone_hands_on_the_recording_until_it_ends():
    async with Microphone(command=["head", "-c", "10000", "/dev/zero"]) as microphone:
        pieces = []
        while piece := await microphone.read():
            pieces.append(piece)
    assert sum(map(len, pieces)) == 10000

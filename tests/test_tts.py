"""The Phonon client turns the server's stream of events into PCM, and its failures into plain messages."""

import base64
import json

import httpx
import numpy as np
import pytest

from speech_basis.speaking.tts import AFTER, BEFORE, FADE, GATHER, Edges, PhononTTS, TTSError


def events(*items: dict) -> bytes:
    return b"".join(json.dumps(item).encode() + b"\n" for item in items)


def audio(*samples: int) -> dict:
    return {"type": "audio", "pcm": base64.b64encode(np.array(samples, "<i2").tobytes()).decode(), "t": 0.1}


def tts_with(handler, **options) -> PhononTTS:
    tts = PhononTTS(**options)
    tts._client = httpx.AsyncClient(base_url=tts.server.url, transport=httpx.MockTransport(handler))
    return tts


async def collect(tts: PhononTTS, text: str = "Hello.") -> list[bytes]:
    return [piece async for piece in tts.stream(text, "request-1")]


async def test_each_audio_event_becomes_a_piece_of_pcm_at_phonon_s_level():
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(
            200, content=events(audio(*[10000, -10000] * 240), audio(*[20000] * 480), {"type": "done"})
        )

    played = np.frombuffer(b"".join(await collect(tts_with(handler))), "<i2")  # 40 ms: given at the end
    assert played[FADE:480].tolist() == [7079, -7079] * ((480 - FADE) // 2)  # -3 dB, once faded in
    assert played[480:].tolist() == [14158] * 480
    assert sent == [{"text": "Hello.", "voice": "Zoey — American female", "id": "request-1"}]


async def test_a_failure_part_way_is_an_error_with_the_server_s_words():
    reply = events(audio(1), {"type": "error", "detail": "out of memory"})
    with pytest.raises(TTSError, match="out of memory"):
        await collect(tts_with(lambda request: httpx.Response(200, content=reply)))


async def test_a_stream_that_stops_before_done_is_an_error_and_is_cancelled():
    cancelled = []

    def handler(request):
        if request.url.path == "/v1/cancel":
            cancelled.append(json.loads(request.content)["id"])
            return httpx.Response(200, json={})
        return httpx.Response(200, content=events(audio(1)))

    with pytest.raises(TTSError, match="stopped before the sentence was complete"):
        await collect(tts_with(handler))
    assert cancelled == ["request-1"]


async def test_leaving_early_asks_the_server_to_stop():
    cancelled = []

    def handler(request):
        if request.url.path == "/v1/cancel":
            cancelled.append(json.loads(request.content)["id"])
            return httpx.Response(200, json={})
        return httpx.Response(
            200, content=events(audio(*[9000] * GATHER), audio(*[9000] * 480), {"type": "done"})
        )

    stream = tts_with(handler).stream("Hello.", "request-1")
    await anext(stream)
    await stream.aclose()
    assert cancelled == ["request-1"]


async def test_a_refusal_and_an_absent_server_say_what_happened():
    refused = tts_with(lambda request: httpx.Response(422, json={"detail": "unknown voice “Nobody”"}))
    with pytest.raises(TTSError, match="unknown voice"):
        await collect(refused)

    def down(request):
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(TTSError, match="Phonon is not reachable .* setups/local.sh start"):
        await collect(tts_with(down))


async def test_voices_are_listed_in_the_server_s_order():
    tts = tts_with(
        lambda request: httpx.Response(200, json={"voices": ["Zoey — American female", "Juniper"]})
    )
    assert await tts.voices() == ["Zoey — American female", "Juniper"]


@pytest.mark.parametrize("pcm", ["not base64!", base64.b64encode(b"odd").decode(), 7])
async def test_audio_that_is_not_16_bit_pcm_is_a_tts_error(pcm):
    reply = events({"type": "audio", "pcm": pcm})
    with pytest.raises(TTSError, match="cannot read"):
        await collect(tts_with(lambda request: httpx.Response(200, content=reply)))


def test_a_sentence_s_edges_are_trimmed_to_a_natural_pause_and_its_click_is_gone():
    ms = 24  # samples in a millisecond at 24 kHz
    click = np.array([-23, -27, -44, -112, -116, -92, -72, -77] + [0] * (152 * ms - 8), "<i2")  # then quiet
    word = (np.sin(np.arange(300 * ms) / 5) * 8000).astype("<i2")
    comma, silence = np.zeros(200 * ms, "<i2"), np.full(700 * ms, -2, "<i2")
    made = np.concatenate([click, word, comma, word, silence])
    # As the server sends it: 80 ms frames, or what was made since the last piece, the last one carrying the
    # end of the speech and all the silence after it.
    for size in (80 * ms, 1280 * ms):
        edges = Edges()
        pieces = [made[i : i + size] for i in range(0, len(made), size)]
        given = [edges.feed(p.tobytes()) for p in pieces] + [edges.end()]
        played = np.frombuffer(b"".join(given), "<i2")
        assert len(next(g for g in given if g)) >= GATHER * 2  # 200 ms in hand before any plays

        assert np.abs(played[:BEFORE]).max() <= 1  # before the first sound: no click
        expected = BEFORE + len(word) * 2 + len(comma) + AFTER  # 0.7 s of silence after it: 0.2 s
        assert expected - 10 * ms <= len(played) <= expected + 10 * ms
        assert (played[BEFORE + len(word) + 10 * ms : BEFORE + len(word) + 190 * ms] == 0).all()  # the comma
        assert played[-1] == 0  # faded out

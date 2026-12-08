"""Each speech model is set up and answers: Parakeet transcribes, Phonon streams speech, and Silero is in
place."""

import base64
import hashlib
import io
import json
import random
import wave

import httpx
import pytest

from speech_basis.servers import PARAKEET, PHONON, check, silero_model

pytestmark = pytest.mark.models

SILERO_SHA256 = "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3"


def noise_wav(seconds: float = 1.0) -> bytes:
    """Loud enough to pass Parakeet's silence gate; it says nothing, so the text may be empty."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        samples = (random.randint(-3000, 3000) for _ in range(int(16000 * seconds)))
        wav.writeframes(b"".join(sample.to_bytes(2, "little", signed=True) for sample in samples))
    return buffer.getvalue()


async def test_parakeet_answers_with_a_transcript():
    async with httpx.AsyncClient(timeout=60) as http:
        health = await check(PARAKEET, http)
        assert "parakeet" in health["model"]
        reply = await http.post(
            f"{PARAKEET.url}/v1/transcribe", content=noise_wav(), headers={"Content-Type": "audio/wav"}
        )
    reply.raise_for_status()
    body = reply.json()
    assert isinstance(body["text"], str)
    assert body["seconds"] == pytest.approx(1.0)


async def first_voice(http: httpx.AsyncClient) -> str:
    voices = (await http.get(f"{PHONON.url}/v1/voices")).json()["voices"]
    assert voices
    return voices[0]


async def test_the_voices_the_library_reads_are_the_ones_phonon_speaks_in():
    from speech_basis.speaking.voices import phonon_voices

    async with httpx.AsyncClient(timeout=60) as http:
        await check(PHONON, http)
        listed = (await http.get(f"{PHONON.url}/v1/voices")).json()["voices"]
        voices = phonon_voices()
        assert [voice.id for voice in voices] == [label.partition(" — ")[0] for label in listed]
        request = {"text": "Hello.", "voice": voices.voices[0].id, "id": "model-test-by-name"}
        async with http.stream("POST", f"{PHONON.url}/v1/stream/speak", json=request) as reply:
            assert reply.status_code == 200  # asked for by its catalog name
            assert '"done"' in (await reply.aread()).decode()


async def test_phonon_streams_speech_as_it_is_made():
    async with httpx.AsyncClient(timeout=60) as http:
        await check(PHONON, http)
        request = {"text": "Hello there.", "voice": await first_voice(http), "id": "model-test-speak"}
        events = []
        async with http.stream("POST", f"{PHONON.url}/v1/stream/speak", json=request) as reply:
            reply.raise_for_status()
            async for line in reply.aiter_lines():
                if line:
                    events.append(json.loads(line))
    audio = [event for event in events if event["type"] == "audio"]
    assert len(audio) > 1  # arrived in pieces, not as one take
    assert events[-1]["type"] == "done"
    assert events[-1]["first_audio"] < events[-1]["seconds"]
    samples = sum(len(base64.b64decode(event["pcm"])) // 2 for event in audio)
    assert samples / 24000 == pytest.approx(events[-1]["audio_seconds"], abs=0.01)


async def test_phonon_stops_a_cancelled_request():
    async with httpx.AsyncClient(timeout=60) as http:
        text = "This sentence is long enough that it will still be speaking when it is told to stop. " * 3
        request = {"text": text, "voice": await first_voice(http), "id": "model-test-cancel"}
        events = []
        async with http.stream("POST", f"{PHONON.url}/v1/stream/speak", json=request) as reply:
            async for line in reply.aiter_lines():
                if not line:
                    continue
                events.append(json.loads(line))
                if len(events) == 1:
                    await http.post(f"{PHONON.url}/v1/cancel", json={"id": request["id"]})
    assert events[-1] == {"type": "error", "detail": "cancelled"}


def test_silero_model_is_the_pinned_release():
    assert hashlib.sha256(silero_model().read_bytes()).hexdigest() == SILERO_SHA256


async def test_phonon_serves_the_next_request_after_a_client_walks_away_mid_sentence():
    """A reply cut short closes its connection mid-stream; the server must not be left held by it."""
    import asyncio

    async with httpx.AsyncClient(timeout=10) as http:
        voice = await first_voice(http)
        long = {"text": "This sentence goes on for quite a while before it ends. " * 4, "voice": voice}
        async with http.stream("POST", f"{PHONON.url}/v1/stream/speak", json=long) as reply:
            async for line in reply.aiter_lines():
                if line:
                    break  # one piece, then the client is gone
        short = {"text": "Hello again.", "voice": voice}
        async with asyncio.timeout(5):
            async with http.stream("POST", f"{PHONON.url}/v1/stream/speak", json=short) as reply:
                events = [json.loads(line) async for line in reply.aiter_lines() if line]
    assert events[-1]["type"] == "done"


async def test_phonon_keeps_no_cancel_for_a_request_already_finished():
    """A client cancels whenever it stops reading early, often after the speech was made: those cancels, and
    the requests themselves, must not pile up in the server for as long as it runs."""
    async with httpx.AsyncClient(timeout=30) as http:
        voice = await first_voice(http)
        for n in range(20):
            request = {"text": "Hi.", "voice": voice, "id": f"model-test-late-{n}"}
            async with http.stream("POST", f"{PHONON.url}/v1/stream/speak", json=request) as reply:
                [line async for line in reply.aiter_lines()]  # all of it: the request has finished
            await http.post(f"{PHONON.url}/v1/cancel", json={"id": request["id"]})  # then the late cancel
        health = await check(PHONON, http)
    assert (health["running"], health["cancelled"]) == (0, 0)

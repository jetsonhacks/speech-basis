"""Hearing with the real Silero and Parakeet, on Phonon's speech played in as a microphone would deliver
it."""

import math
import random
import re
from array import array

import pytest

from speech_basis.hearing.asr import ParakeetASR
from speech_basis.hearing.hearing import Hearing
from speech_basis.hearing.vad import SAMPLE_RATE, SileroModel, SileroSegmenter, SileroVAD
from speech_basis.speaking.tts import PhononTTS
from tools.played_in import microphone_playing, spoken_16k

pytestmark = pytest.mark.models


async def spoken(text: str) -> bytes:
    """Phonon's speech for ``text``, at 16 kHz."""
    async with PhononTTS() as tts:
        return await spoken_16k(tts, text)


def silence(seconds: float) -> bytes:
    return bytes(2 * round(seconds * SAMPLE_RATE))


def words(text: str) -> list[str]:
    return re.findall(r"[a-z']+", text.lower())


async def hear(audio: bytes, tmp_path, wait_for_rest_ms: int = 0) -> list:
    path = tmp_path / "microphone.pcm"
    path.write_bytes(audio)
    microphone = microphone_playing(path)
    async with Hearing(microphone, SileroVAD(), ParakeetASR(), wait_for_rest_ms=wait_for_rest_ms) as hearing:
        return [heard async for heard in hearing]


async def test_phonon_s_speech_is_heard_as_the_same_words(tmp_path):
    text = "Please turn on the kitchen lights."
    (line,) = await hear(silence(0.5) + await spoken(text) + silence(1.0), tmp_path)
    assert words(line.text) == words(text)
    assert line.hearing_seconds < 1.0  # the end silence (half a second), then Parakeet


async def test_a_pause_mid_sentence_is_heard_as_one_line_when_asked(tmp_path):
    # Phonon reads most fragments as whole sentences, and Parakeet then ends them with a period. This one it
    # leaves open, as a person trailing off would.
    first, rest = await spoken("Turn on the lights in the"), await spoken("kitchen and the hallway.")
    audio = silence(0.5) + first + silence(0.65) + rest + silence(1.5)
    assert len(await hear(audio, tmp_path)) == 2  # without the wait: two lines
    (line,) = await hear(audio, tmp_path, wait_for_rest_ms=800)
    assert line.joined and words(line.text) == words("Turn on the lights in the kitchen and the hallway.")


def test_the_real_model_makes_no_utterance_of_noise_or_a_hum():
    rng = random.Random(1)
    noise = array("h", (int(max(-1, min(1, rng.gauss(0, 0.01))) * 32767) for _ in range(3 * SAMPLE_RATE)))
    hum = array("h", (int(0.2 * 32767 * math.sin(2 * math.pi * 220 * i / SAMPLE_RATE)) for i in range(32000)))
    segmenter = SileroSegmenter(SileroModel())
    assert segmenter.feed(noise.tobytes() + hum.tobytes() + silence(1.0)) == []

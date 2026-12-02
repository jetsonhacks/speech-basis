"""The wake word with the real models: Phonon says a name, Parakeet writes it, and hearing finds it."""

import pytest

from speech_basis.hearing.asr import ParakeetASR
from speech_basis.hearing.hearing import Hearing
from speech_basis.hearing.vad import SileroVAD
from speech_basis.hearing.wake import WakeWord
from tests.with_models.test_hearing_parakeet import silence, spoken, words
from tools.played_in import microphone_playing

pytestmark = pytest.mark.models


async def test_a_line_said_to_juniper_is_addressed_and_another_is_not(tmp_path):
    audio = silence(0.5) + await spoken("The garden looks lovely today.") + silence(1.0)
    audio += await spoken("Hey Juniper, what time is it?") + silence(1.0)
    path = tmp_path / "microphone.pcm"
    path.write_bytes(audio)
    microphone = microphone_playing(path)
    hearing = Hearing(microphone, SileroVAD(), ParakeetASR(), wait_for_rest_ms=0, wake=WakeWord("Juniper"))
    async with hearing:
        other, addressed = [heard async for heard in hearing]
    assert other.addressed is False and other.prompt is None
    assert addressed.addressed and words(addressed.prompt) == ["what", "time", "is", "it"]

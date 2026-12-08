"""Speaking with the real Phonon: normalized sentences are streamed, and the first is heard before the rest
is made. The speaker writes to a file, so no device is needed."""

import asyncio

import pytest

from speech_basis.speaking.speaker import BYTES_PER_SECOND, PipeWireSpeaker
from speech_basis.speaking.speaking import Speaking
from speech_basis.speaking.tts import PhononTTS, TTSError

pytestmark = pytest.mark.models


async def arriving(*pieces: str, gap: float):
    for piece in pieces:
        yield piece
        await asyncio.sleep(gap)


async def test_streamed_text_is_spoken_sentence_by_sentence(tmp_path):
    out = tmp_path / "speech.pcm"
    async with Speaking(PipeWireSpeaker(command=["sh", "-c", f"cat > {out}"]), PhononTTS()) as speaking:
        text = arriving(
            "It costs $3.50 at 10:30. ", "The second sentence ", "arrives a little later.", gap=0.5
        )
        spoken = await speaking.say(text)
    first, second = spoken.sentences
    assert first.said == "It costs three dollars and fifty cents at ten thirty."
    assert second.text == "The second sentence arrives a little later."
    assert first.seconds > 1 and second.seconds > 1
    # Speaking adds little before the first sound: Phonon's first frame, not the whole sentence.
    assert spoken.first_sound_seconds < 0.5
    assert spoken.first_sound_at < spoken.started_at + 1.0  # well before the last piece arrived
    assert out.stat().st_size == pytest.approx((first.seconds + second.seconds) * BYTES_PER_SECOND, abs=2)


async def test_an_unknown_voice_is_refused_with_the_server_s_words(tmp_path):
    speaker = PipeWireSpeaker(command=["sh", "-c", f"cat > {tmp_path / 'speech.pcm'}"])
    async with Speaking(speaker, PhononTTS(voice="Nobody")) as speaking:
        with pytest.raises(TTSError, match="unknown voice"):
            await speaking.say("Hello.")

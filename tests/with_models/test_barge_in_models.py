"""Barge-in with the real models: Silero hears a voice talking over Phonon's reply, speaking stops, and
Parakeet hears what was said as the next line. The speaker is a file, the microphone a recording."""

import re

import pytest

from speech_basis.hearing.asr import ParakeetASR
from speech_basis.hearing.hearing import Hearing
from speech_basis.hearing.vad import SileroVAD
from speech_basis.speaking.speaker import PipeWireSpeaker
from speech_basis.speaking.speaking import Speaking
from speech_basis.speaking.tts import PhononTTS
from tests.with_models.test_hearing_parakeet import silence, spoken
from tools.played_in import microphone_playing

pytestmark = pytest.mark.models

REPLY = (
    "Here is a long answer, with several sentences in it. It goes on for a while, so that there is time to "
    "talk over it. Each sentence is made while the one before it plays. Nobody should have to wait for it "
    "to finish. That is what barge-in is for."
)


async def test_a_voice_over_the_reply_stops_it_and_is_heard_as_the_next_line(tmp_path):
    words = "Wait, stop for a moment please."
    recording = tmp_path / "microphone.pcm"
    recording.write_bytes(silence(1.5) + await spoken(words) + silence(1.5))
    microphone = microphone_playing(recording)
    speaker = PipeWireSpeaker(command=["sh", "-c", f"cat > {tmp_path / 'speaker.pcm'}"])
    async with Hearing(microphone, SileroVAD(), ParakeetASR(), watch_health=False) as hearing:
        async with Speaking(speaker, PhononTTS(), hearing=hearing) as speaking:
            said = await speaking.say(REPLY, barge_in=True)
        line = await anext(aiter(hearing))
    assert said.interrupted
    assert said.sentences[0].heard_seconds > 0  # it had begun
    assert said.heard_text != said.text and any(s.heard_seconds == 0 for s in said.sentences)
    assert re.findall(r"[a-z]+", line.text.lower()) == re.findall(r"[a-z]+", words.lower())  # every word

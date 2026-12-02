"""Speech played in as a microphone would deliver it: for measuring and testing hearing without a person.

Phonon says the words; its 24 kHz speech is resampled simply to 16 kHz (good enough to be recognized) and its
own silence before and after trimmed. A recording is then played into hearing by a small program standing in
for ``pw-record``: a 32 ms window at a time, in real time, as the microphone would deliver it.
"""

import sys
from pathlib import Path

import numpy as np

from speech_basis.hearing.microphone import Microphone
from speech_basis.speaking.tts import PhononTTS

# Writes a file to stdout a 32 ms window at a time, in real time, as pw-record would.
PACED = "import sys, time\nwith open(sys.argv[1], 'rb') as f:\n    while piece := f.read(1024):\n" + (
    "        sys.stdout.buffer.write(piece); sys.stdout.flush(); time.sleep(0.032)\n"
)


async def spoken_16k(tts: PhononTTS, text: str) -> bytes:
    """Phonon's speech for ``text``, at 16 kHz, its own silence trimmed."""
    pcm = b"".join([piece async for piece in tts.stream(text)])
    at_24k = np.frombuffer(pcm, "<i2").astype(np.float32)
    at_16k = np.interp(np.arange(0, len(at_24k), 1.5), np.arange(len(at_24k)), at_24k)
    sound = np.flatnonzero(np.abs(at_16k) > 500)
    return at_16k[sound[0] : sound[-1] + 1].astype("<i2").tobytes()


def microphone_playing(recording: Path) -> Microphone:
    """A microphone that hears ``recording`` (16 kHz mono PCM), in real time, then ends."""
    return Microphone(command=[sys.executable, "-c", PACED, str(recording)])

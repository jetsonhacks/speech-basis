"""Sounds: an application's own sounds in what it says, a chime before the words and pulses while it thinks.

Speech isn't the only thing a spoken application plays. A chime says "this is for you" before an
announcement. And while the application works out an answer (a slow lookup, a language model thinking),
the room is silent, and a silent room sounds like nothing is happening: a soft pulse says it is still
working.

Both go into the same stream as the words, so neither cuts the other off. `speaking.sound` plays a sound
after what has been said and before what follows: it returns as the chime begins, so the words are made
while it plays, and they follow it. `speaking.sound_in_gap` plays a sound only into a gap: while `say` is
waiting for the application's text and everything said so far has been heard. While words are being made
or are still to be heard, it plays nothing, so a pulse never lands on top of a word.

This asks a question twice, with an answer that takes five seconds to work out: once plainly, once with a
chime first and pulses while it waits.

Start the speech servers first (setups/local.sh start), then run it:
    uv run examples/sounds.py
"""

import asyncio
import sys

import numpy as np

from speech_basis.audio import SPEAKING_RATE
from speech_basis.servers import PHONON, ServerUnavailable, check
from speech_basis.speaking.speaker import default_speaker
from speech_basis.speaking.speaking import Speaking
from speech_basis.speaking.tts import PhononTTS

THINKING_SECONDS = 5.0  # how long the answer takes to work out
PULSE_EVERY = 0.8  # seconds from one pulse to the next


def tone(hz: float, seconds: float, level: float) -> np.ndarray:
    """A sine at ``hz`` that fades out, as 16-bit samples would hold it once scaled."""
    t = np.arange(round(seconds * SPEAKING_RATE)) / SPEAKING_RATE
    return level * np.sin(2 * np.pi * hz * t) * np.exp(-t * 6 / seconds)


def pcm(samples: np.ndarray) -> bytes:
    """Samples, as the speaker takes them: 16-bit mono at 24 kHz."""
    return (samples * 32767).astype("<i2").tobytes()


CHIME = pcm(np.concatenate([tone(880, 0.25, 0.3), tone(1320, 0.5, 0.3)]))  # two notes, rising
PULSE = pcm(tone(220, 0.2, 0.15))  # one low, soft note


async def answer():
    """The application's text: a first line at once, the rest once it has been worked out."""
    yield "Let me check the forecast. "
    await asyncio.sleep(THINKING_SECONDS)
    yield "Tomorrow will be sunny, with a high of 64 degrees."


async def pulses(speaking: Speaking) -> None:
    """A pulse every so often, whenever there is a gap to put it in."""
    while True:
        if await speaking.sound_in_gap(PULSE):
            print("  (pulse)")
        await asyncio.sleep(PULSE_EVERY)


async def main() -> None:
    try:
        await check(PHONON)
    except ServerUnavailable as error:
        sys.exit(str(error))
    async with Speaking(default_speaker(), PhononTTS()) as speaking:
        print("Plainly: silence while the answer is worked out.")
        await speaking.say(answer(), on_sentence=lambda sentence: print(f"  {sentence.text}"))

        print("\nWith a chime first, and pulses while it waits.")
        print("  (chime)")
        await speaking.sound(CHIME)
        pulsing = asyncio.create_task(pulses(speaking))
        try:
            await speaking.say(answer(), on_sentence=lambda sentence: print(f"  {sentence.text}"))
        finally:
            pulsing.cancel()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print()

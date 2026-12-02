"""Speak: type a line, and hear it.

Your text goes through every step of speaking: cut into sentences, normalized into words, made into speech
by Phonon a frame at a time, and played on your default speaker as each frame arrives. After each line, it
shows how long it took from the sentence to its first sound: that is the time speaking adds.

Start the speech servers first (setups/local.sh start), then run it:
    uv run examples/speak.py
Or speak a line and stop:  uv run examples/speak.py "It's 10:30, time for coffee."
"""

import asyncio
import sys

from speech_basis.servers import PHONON, ServerUnavailable, check
from speech_basis.speaking.speaker import default_speaker
from speech_basis.speaking.speaking import Speaking
from speech_basis.speaking.tts import PhononTTS


async def speak(speaking: Speaking, line: str) -> None:
    spoken = await speaking.say(line)
    for sentence in spoken.sentences:
        if sentence.said != sentence.text:
            print(f"  said as: {sentence.said}")
    if spoken.first_sound_seconds is not None:  # None: there was nothing to say
        print(f"  first sound {1000 * spoken.first_sound_seconds:.0f} ms after the sentence was ready\n")


async def main(lines: list[str]) -> None:
    try:
        await check(PHONON)
    except ServerUnavailable as error:
        sys.exit(str(error))
    async with Speaking(default_speaker(), PhononTTS()) as speaking:
        if lines:
            for line in lines:
                await speak(speaking, line)
            return
        print("Type a line and press Enter to hear it. An empty line ends.\n")
        while line := (await asyncio.to_thread(input, "> ")).strip():
            await speak(speaking, line)


if __name__ == "__main__":
    try:
        asyncio.run(main(sys.argv[1:]))
    except (KeyboardInterrupt, EOFError):
        print()

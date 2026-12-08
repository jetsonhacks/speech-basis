"""Stretch: several lines said one after another, with no gap between them.

An application often has several things to say in a row: the steps of a recipe, each a line of its own,
with something to do between them (show the step, move a robot's arm). Each `say` returns once what it
said has been heard, which is what a conversation wants: the application knows the person heard it. But
then the next line starts only after the last sound of the one before and the first synthesis of its own,
and between the two the room is quiet.

Inside ``async with speaking.stretch():`` a `say` returns as soon as its audio is written to the speaker,
which is just ahead of what is being heard. The next line's synthesis starts while the last is still
playing, and it follows on the speaker without a gap. Leaving the stretch waits until all of it is heard.

This says three lines twice: once each on its own, once as one stretch. Listen for the pauses between them,
and see when each line's first sound came.

Start the speech servers first (setups/local.sh start), then run it:
    uv run examples/stretch.py
"""

import asyncio
import sys
import time

from speech_basis.servers import PHONON, ServerUnavailable, check
from speech_basis.speaking.speaker import default_speaker
from speech_basis.speaking.speaking import Speaking
from speech_basis.speaking.tts import PhononTTS

LINES = [
    "First, heat the oven to 350 degrees.",
    "Then mix the flour, the sugar and two eggs.",
    "Last, bake it for 25 minutes.",
]


async def say_lines(speaking: Speaking, started: float) -> None:
    for line in LINES:
        await speaking.say(line, on_sentence=lambda sentence: began(started, sentence.text))


def began(started: float, line: str) -> None:
    print(f"  {time.monotonic() - started:4.1f} s  {line}")


async def main() -> None:
    try:
        await check(PHONON)
    except ServerUnavailable as error:
        sys.exit(str(error))
    async with Speaking(default_speaker(), PhononTTS()) as speaking:
        print("Each line on its own: each waits until the one before has been heard.")
        started = time.monotonic()
        await say_lines(speaking, started)
        print(f"  {time.monotonic() - started:4.1f} s  (all heard)\n")

        print("As one stretch: each line follows the one before on the speaker.")
        started = time.monotonic()
        async with speaking.stretch():
            await say_lines(speaking, started)
        print(f"  {time.monotonic() - started:4.1f} s  (all heard)")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print()

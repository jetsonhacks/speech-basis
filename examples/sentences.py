"""Sentences: speaking text while it is still being written, instead of waiting for all of it.

An application's text often arrives in pieces: a language model writes a few words at a time. Waiting for
the whole text before speaking means silence for as long as the writing takes. Speaking cuts the text into
sentences as it arrives and speaks each one as soon as it is whole, so the first sentence is heard while
the rest is still being written. A sentence is the smallest piece that can be spoken well: the normalizer
needs all of it ("4" + "2°C" is one number), and so does the speech model, for its rhythm.

This writes the same text twice, a few words at a time, at about the pace of a small language model: once
spoken as it arrives, once after waiting for all of it. Watch when the first sound comes.

Start the speech servers first (setups/local.sh start), then run it:
    uv run examples/sentences.py
"""

import asyncio
import sys
import time

from speech_basis.servers import PHONON, ServerUnavailable, check
from speech_basis.speaking.sentences import SentenceBuffer
from speech_basis.speaking.speaker import default_speaker
from speech_basis.speaking.speaking import Speaking
from speech_basis.speaking.tts import PhononTTS

TEXT = (
    "The weather today is mild, with a high of 64 degrees. "
    "Clouds will move in by the afternoon, with a small chance of rain after 6 p.m. tonight. "
    "Tomorrow looks brighter, so it is a good day to plan a walk."
)
WORDS_PER_SECOND = 8  # roughly how fast a small language model writes


async def written(started: float):
    """The text, a word at a time, at the pace a model might write it; each sentence's end is shown."""
    ends = SentenceBuffer()  # the same cutting speaking does, here only to show where sentences end
    for word in TEXT.split(" "):
        await asyncio.sleep(1 / WORDS_PER_SECOND)
        for sentence in ends.add(word + " "):
            print(f"  {time.monotonic() - started:4.1f} s  written: ...{sentence[-30:]}")
        yield word + " "


async def everything(started: float) -> str:
    return "".join([word async for word in written(started)])


async def main() -> None:
    try:
        await check(PHONON)
    except ServerUnavailable as error:
        sys.exit(str(error))
    async with Speaking(default_speaker(), PhononTTS()) as speaking:
        print("Spoken as it arrives:")
        started = time.monotonic()
        await speaking.say(written(started), on_sentence=lambda sentence: heard(started, sentence))

        print("\nSpoken after waiting for all of it:")
        started = time.monotonic()
        text = await everything(started)
        await speaking.say(text, on_sentence=lambda sentence: heard(started, sentence))


def heard(started: float, sentence) -> None:
    print(f"  {time.monotonic() - started:4.1f} s      heard: {sentence.text[:40]}...")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print()

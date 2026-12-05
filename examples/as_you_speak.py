"""As you speak: the words appear while you are still saying them, then the clean line.

A line is recognized once you stop: the end-of-utterance silence has to pass first, so a screen that shows
only lines shows nothing while you talk. With ``partial_every_ms``, the utterance so far is recognized every
400 ms of speech while it goes on, and handed on as a partial: the words heard so far, growing as you speak.
A partial decides nothing. When you stop, the whole utterance is recognized afresh, and that is the line,
filled pauses taken out. A partial that comes back after its utterance has ended is let go.

It also says the moment it hears you begin (``on_speech``), before any words are recognized: what an
application would use to stop a sound of its own, or show that it is listening.

Say a long sentence, slowly. Each partial is shown in place, growing, then the line under it. Pause in the
middle of a sentence ("Tell me about the..."), and the partials of what follows show the two joined: what the
line will be, if it ends so.

Run it:  uv run examples/as_you_speak.py
Choose how often:  ... --every 200  (milliseconds of speech; 0 turns partials off)
(start the speech servers first: setups/local.sh start)
"""

import argparse
import asyncio
import sys

from _terminal import COLOR, NOTE, not_heard, paint, you  # how the examples show a conversation

from speech_basis.hearing.asr import ParakeetASR
from speech_basis.hearing.hearing import Hearing
from speech_basis.hearing.microphone import default_microphone
from speech_basis.hearing.partials import Partial
from speech_basis.hearing.vad import SileroProfile, SileroVAD, VadUnavailable
from speech_basis.servers import PARAKEET, ServerUnavailable, check


def show(partial: Partial) -> None:
    """The words so far, in place of the ones before (on a terminal); joined to an unfinished line, if one
    waits."""
    text = partial.joined if partial.joined is not None else partial.text
    line = f"  {partial.seconds:4.1f} s  {text}"
    if COLOR:
        print("\r\033[K" + paint(NOTE, line), end="", flush=True)
    else:
        print(line, flush=True)


def speech(begun: bool) -> None:
    """Speech has begun, before any word of it is recognized; or it has ended."""
    if begun and COLOR:  # shown in place, until the first partial takes its place
        print("\r\033[K" + paint(NOTE, "  (you are speaking)"), end="", flush=True)
    elif begun:
        print(paint(NOTE, "  (you are speaking)"), flush=True)


async def main(every_ms: int) -> None:
    try:
        await check(PARAKEET)
        vad = SileroVAD(profile=SileroProfile(partial_every_ms=every_ms))
    except (ServerUnavailable, VadUnavailable) as error:
        sys.exit(str(error))
    microphone = default_microphone()
    hearing = Hearing(microphone, vad, ParakeetASR(), on_partial=show, on_recognition_error=not_heard)
    hearing.on_speech = speech
    async with hearing as heard:
        often = f"every {every_ms} ms of speech" if every_ms else "partials off"
        print(f"Listening on {microphone.description} ({often}). Speak; Ctrl-C stops.\n")
        async for line in heard:
            if COLOR:
                print("\r\033[K", end="")
            you(f"  line:   {line.text}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--every", type=int, default=400, metavar="MS", help="a partial every MS of speech")
    arguments = parser.parse_args()
    try:
        asyncio.run(main(arguments.every))
    except KeyboardInterrupt:
        print()

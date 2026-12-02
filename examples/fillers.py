"""Filled pauses: the "uh" and "um" speech recognition writes down, taken out of the text.

People hesitate when they talk. Speech recognition is faithful, so its text keeps every "uh", "um" and "er".
Left in, each one reaches whatever reads the line next: a command matcher misses "uh, stop", and a language
model has to be told to ignore them. Taken out of the text once, right where the line is heard, nothing
after needs to know they were there. The line as heard is kept beside the clean one.

Run it:  uv run examples/fillers.py
Or try your own lines:  uv run examples/fillers.py "Um, so, uh, what time is it?"
Or say them:  uv run examples/fillers.py --listen
(start the speech servers first: setups/local.sh start)
"""

import asyncio
import sys

from speech_basis.hearing.asr import ASRError, ParakeetASR
from speech_basis.hearing.fillers import without_filled_pauses
from speech_basis.hearing.microphone import default_microphone
from speech_basis.hearing.vad import SileroVAD, VadUnavailable
from speech_basis.servers import PARAKEET, ServerUnavailable, check

# Lines as speech recognition writes them down.
HEARD = [
    "Uh let's take a look at the last story.",
    "Okay, uh, stop.",
    "Er, um, next story please",
    "What time is it, um?",
    "Hmm... I think so.",
    "Um, uh...",  # nothing but hesitation: there is no line
    # These look like pauses but are words, and stay:
    "Uh-huh.",  # a backchannel: it means yes
    "Mm-hmm, go on.",
    "The umpire made a call.",
    "So, what's next?",  # "so" is a discourse marker: it carries meaning
]


def show(heard: str) -> None:
    clean = without_filled_pauses(heard)
    if clean == heard:
        print(f"  heard  {heard}\n  clean  (unchanged)\n")
    elif not clean:
        print(f"  heard  {heard}\n  clean  (nothing was said)\n")
    else:
        print(f"  heard  {heard}\n  clean  {clean}\n")


async def listen() -> None:
    """Each thing you say, as Parakeet wrote it down and with its filled pauses taken out."""
    try:
        await check(PARAKEET)
        vad = SileroVAD()
    except (ServerUnavailable, VadUnavailable) as error:
        sys.exit(str(error))
    segmenter = vad.segmenter()
    async with default_microphone() as microphone, ParakeetASR() as asr:
        print(f'Listening on {microphone.description}. Say something with an "um" in it; Ctrl-C stops.\n')
        while pcm := await microphone.read():
            for utterance in await asyncio.to_thread(segmenter.feed, pcm):
                try:
                    text = (await asr.transcribe(utterance.pcm)).text
                except ASRError as error:  # its server stopped, say: say so, and go on listening
                    print(f"  [not heard: {error}]\n")
                    continue
                if text:
                    show(text)


if __name__ == "__main__":
    print((__doc__ or "").split("\n\n")[0] + "\n")
    if "--listen" in sys.argv:
        try:
            asyncio.run(listen())
        except KeyboardInterrupt:
            print()
        sys.exit()
    for line in sys.argv[1:] or HEARD:
        show(line)

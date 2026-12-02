"""Listen: where speech begins and ends, as voice activity detection hears it.

A microphone hears everything. Before anything can be recognized, the stream has to be cut into utterances:
one for each thing said, from just before the first word to just after the last. Silero VAD hears each
32 ms of audio and says how likely it is to be speech. Speech begins at the first likely window; it ends after
half a second below. Speak, pause, and speak again: each utterance is shown as it begins and ends. A cough or
a click, too short to be speech, is let go.

Run it:  uv run examples/listen.py
(Silero's model must be set up once: setups/local.sh setup)
"""

import asyncio
import sys
import time

from speech_basis.hearing.microphone import default_microphone
from speech_basis.hearing.vad import SileroVAD, VadUnavailable


async def main() -> None:
    try:
        vad = SileroVAD()
    except VadUnavailable as error:
        sys.exit(str(error))
    segmenter = vad.segmenter()
    async with default_microphone() as microphone:
        print(f"Listening on {microphone.description}. Speak; Ctrl-C stops.\n")
        started = time.monotonic()
        while pcm := await microphone.read():
            was = segmenter.speaking
            utterances = await asyncio.to_thread(segmenter.feed, pcm)
            now = time.monotonic() - started
            if segmenter.speaking and not was:
                print(f"  {now:6.1f} s  speech begins")
            for utterance in utterances:
                speech = (utterance.last_speech - utterance.onset) / 16000
                print(f"  {now:6.1f} s  speech ends: an utterance of {speech:.1f} s of speech\n")
            if was and not segmenter.speaking and not utterances:
                print(f"  {now:6.1f} s  too short to be speech: let go\n")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print()

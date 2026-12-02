"""Transcribe: each utterance, as Parakeet writes it down.

The microphone and voice activity detection cut the stream into utterances (see listen.py). Each one is sent
whole to Parakeet, a speech recognition model, which answers with its text. It is shown exactly as Parakeet
wrote it, with how long recognition took: notice the "uh"s and "um"s it keeps (fillers.py takes them out).

Run it:  uv run examples/transcribe.py
(start the speech servers first: setups/local.sh start)
"""

import asyncio
import sys

from speech_basis.hearing.asr import ASRError, ParakeetASR
from speech_basis.hearing.microphone import default_microphone
from speech_basis.hearing.vad import SileroVAD, VadUnavailable
from speech_basis.servers import PARAKEET, ServerUnavailable, check


async def main() -> None:
    try:
        await check(PARAKEET)
        vad = SileroVAD()
    except (ServerUnavailable, VadUnavailable) as error:
        sys.exit(str(error))
    segmenter = vad.segmenter()
    async with default_microphone() as microphone, ParakeetASR() as asr:
        print(f"Listening on {microphone.description}. Speak; Ctrl-C stops.\n")
        while pcm := await microphone.read():
            for utterance in await asyncio.to_thread(segmenter.feed, pcm):
                try:
                    transcript = await asr.transcribe(utterance.pcm)
                except ASRError as error:  # its server stopped, say: say so, and go on listening
                    print(f"  [not heard: {error}]\n")
                    continue
                if transcript.text:
                    print(f"  {transcript.text}")
                else:
                    print("  (nothing: too quiet, or noise)")
                print(
                    f"    {utterance.seconds:.1f} s of audio, "
                    f"recognized in {transcript.round_trip_ms:.0f} ms\n"
                )


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print()

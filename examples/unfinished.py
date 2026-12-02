"""Unfinished: a sentence with a pause in it, heard as one line instead of two.

People stop to think mid-sentence. Voice activity detection only hears the pause, so it ends the utterance,
and half a request is sent on. Parakeet's punctuation tells the halves apart: it ends a whole sentence with
".", "?" or "!", and leaves a trailing-off one open. An open line waits a little (800 ms from its last word)
for the rest; if you go on in time, the two are recognized again as one line.

Try: "Turn on the lights in the..." (pause, as if thinking) "...kitchen and the hallway."
Then run it with --no-wait (waiting off) and say the same, to hear it split in two.

Run it:  uv run examples/unfinished.py
(start the speech servers first: setups/local.sh start)
"""

import asyncio
import sys

from _terminal import not_heard  # how the examples show a conversation

from speech_basis.hearing.asr import ParakeetASR
from speech_basis.hearing.hearing import Hearing
from speech_basis.hearing.microphone import default_microphone
from speech_basis.hearing.unfinished import WAIT_MS
from speech_basis.hearing.vad import SileroVAD, VadUnavailable
from speech_basis.servers import PARAKEET, ServerUnavailable, check


def microphone_health(state: str, detail: str) -> None:
    """Hearing watches the microphone: say when it is muted, stalls, or comes back."""
    print(f"  [microphone {state}: {detail}]")


async def main(wait_ms: int) -> None:
    try:
        await check(PARAKEET)
        vad = SileroVAD()
    except (ServerUnavailable, VadUnavailable) as error:
        sys.exit(str(error))
    microphone = default_microphone()
    hearing = Hearing(
        microphone,
        vad,
        ParakeetASR(),
        wait_for_rest_ms=wait_ms,
        on_health=microphone_health,
        on_recognition_error=not_heard,
    )
    async with hearing:
        waiting = f"an unfinished line waits {wait_ms} ms for the rest" if wait_ms else "no waiting"
        print(f"Listening on {microphone.description} ({waiting}). Speak; Ctrl-C stops.\n")
        async for heard in hearing:
            print(f"  {heard.text}")
            if heard.joined:
                print("    two utterances, heard again as one line")
            print()


if __name__ == "__main__":
    try:
        asyncio.run(main(0 if "--no-wait" in sys.argv else WAIT_MS))
    except KeyboardInterrupt:
        print()

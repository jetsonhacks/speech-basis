"""Wake word: answer only the lines that begin with a name, with no keyword model.

Speech recognition already writes down everything said, so a wake word is a text stage: a line that begins
with the name is addressed, and what follows the name is the prompt. "Begins with" means among the first
four words, with nothing before the name but lead-ins ("so", "hey", "okay") or the end of a sentence:
"Hey Juniper, what time is it?" is addressed; "I told Juniper about it" is not.

Recognition does not always write a name as you would. Try a name first with
tools/wake_names.py, which shows how Parakeet writes it, and add what it finds as spellings.

Run it:  uv run examples/wake_word.py
Or try your own lines:  uv run examples/wake_word.py "Okay Juniper, lights off."
Or say them:  uv run examples/wake_word.py --listen   (another name:  --name Rosemary)
(start the speech servers first: setups/local.sh start)
"""

import argparse
import asyncio
import sys

from _terminal import not_heard  # how the examples show a conversation

from speech_basis.hearing.asr import ParakeetASR
from speech_basis.hearing.hearing import Hearing
from speech_basis.hearing.microphone import default_microphone
from speech_basis.hearing.vad import SileroVAD, VadUnavailable
from speech_basis.hearing.wake import WakeWord
from speech_basis.servers import PARAKEET, ServerUnavailable, check

# Lines as hearing hands them on, filled pauses already taken out.
HEARD = [
    "Juniper, what time is it?",
    "Hey Juniper! Turn on the lights.",
    "Okay, so, Juniper, what's the weather like?",
    "Thank you. Juniper, play some music.",  # a short sentence first: often a sound in the room
    "Juniper.",  # the name alone: it is listening, with nothing yet to do
    # Not addressed:
    "I told Juniper about it.",  # the name, but not at the start
    "Where is Juniper?",
    "Okay, so, well, hey, Juniper, dance.",  # the name is the fifth word: too late
    "What time is it?",
]
QUIET_SECONDS = 20  # the application goes back to waiting for its name after this long without a line


def show(wake: WakeWord, line: str) -> None:
    prompt = wake.prompt(line)
    if prompt is None:
        print(f"  heard   {line}\n  prompt  (not addressed)\n")
    else:
        print(f"  heard   {line}\n  prompt  {prompt or '(the name alone)'}\n")


async def listen(wake: WakeWord) -> None:
    """The application's own standby: it needs the name to start, then hears every line until it is quiet."""
    try:
        await check(PARAKEET)
        vad = SileroVAD()
    except (ServerUnavailable, VadUnavailable) as error:
        sys.exit(str(error))
    async with Hearing(
        default_microphone(), vad, ParakeetASR(), wake=wake, on_recognition_error=not_heard
    ) as hearing:
        hearing.wake_required = True  # waiting for the name: an unaddressed line never waits for its rest
        print(f'Say "{wake.name}, ..." to start; then speak freely. Ctrl-C stops.\n')
        while True:
            try:  # once awake, wait only so long for the next line; a wait cut short loses nothing
                heard = await asyncio.wait_for(
                    anext(hearing), None if hearing.wake_required else QUIET_SECONDS
                )
            except TimeoutError:
                hearing.wake_required = True
                print(f'  ({QUIET_SECONDS} s without a line: say "{wake.name}" to start again)\n')
                continue
            except StopAsyncIteration:
                return
            if hearing.wake_required and not heard.addressed:
                print(f"  not addressed  {heard.text}")
                continue
            prompt = heard.prompt if hearing.wake_required else heard.text
            hearing.wake_required = False
            print(f"  for the application  {prompt or '(the name alone: listening)'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("lines", nargs="*", help="lines to try instead of the examples")
    parser.add_argument("--name", default="Juniper", help="the wake word (default: Juniper)")
    parser.add_argument("--listen", action="store_true", help="say the lines yourself")
    arguments = parser.parse_args()
    wake = WakeWord(arguments.name)
    print((__doc__ or "").split("\n\n")[0] + "\n")
    if arguments.listen:
        try:
            asyncio.run(listen(wake))
        except KeyboardInterrupt:
            print()
        sys.exit()
    for line in arguments.lines or HEARD:
        show(wake, line)

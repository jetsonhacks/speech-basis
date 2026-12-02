"""Normalization: text written the way it is said, before a speech model reads it aloud.

"$3.50 at 10:30 on 11/26/2026" is easy to read and hard to say. A speech model left to guess may say "dollar
three point five oh". Normalizing rewrites it in words first, in named stages that each fix one kind of
problem, so the model only has to say words. Each sentence below shows the stages that changed it; a stage
that found nothing to do is not shown. The text as written is kept: only what is sent to be spoken changes.

The library knows ordinary English. The names and terms of what an application talks about are the
application's to add, as its own stage; the last part shows one for a Jetson's power tools.

Run it:  uv run examples/normalize.py
Or try your own:  uv run examples/normalize.py "The meeting is at 2:15 p.m. in Room 4B."
Hear the difference:  uv run examples/normalize.py --speak
(each sentence is spoken as written, then normalized; start the servers first: setups/local.sh start)
"""

import asyncio
import re
import sys

from speech_basis.servers import PHONON, ServerUnavailable, check
from speech_basis.speaking.normalize import Stage, phonon
from speech_basis.speaking.speaker import default_speaker
from speech_basis.speaking.speaking import Speaking
from speech_basis.speaking.tts import PhononTTS

WRITTEN = [
    "It costs $3.50 at 10:30 on 11/26/2026.",
    "Call 555-123-4567, ext. 4021.",  # digit by digit, as people read phone numbers
    "The GPU is at 61.2°C and draws 24.6 W.",  # a lone "W" is first made "watts", so normt2s knows it
    "Meet me at 3:30 p.m. in Room 12B.",
    "Built between 1936 and 1937.",  # years, not counts
    "Please restart the robot when you are ready.",  # ordinary text is never changed
]


def jetson_words(text: str) -> str:
    """An application's own stage: how its tools' names are said. It leaves the numbers for normt2s."""
    text = re.sub(r"\bnvpmodel\b", "N V P model", text)
    text = re.sub(r"\btegrastats\b", "tegra stats", text)
    return re.sub(r"\bMAXN_SUPER\b", "max N super", text)


def show(pipeline, written: str) -> None:
    print(f"  written  {written}")
    steps = pipeline.trace(written)
    width = max((len(name) for name, _ in steps), default=0)
    for name, after in steps:
        print(f"    {name.ljust(width)}  {after}")
    print(f"  said     {steps[-1][1] if steps else '(unchanged)'}\n")


async def hear(texts: list[str]) -> None:
    """Each sentence twice: sent to Phonon as written (it guesses), then normalized first."""
    try:
        await check(PHONON)
    except ServerUnavailable as error:
        sys.exit(str(error))
    pipeline = phonon()
    async with Speaking(default_speaker(), PhononTTS(), normalize=None) as speaking:
        for text in texts:
            print(f"  as written  {text}")
            await speaking.say(text)
            print(f"  normalized  {pipeline(text)}\n")
            await speaking.say(pipeline(text))


if __name__ == "__main__":
    speak = "--speak" in sys.argv
    texts = [arg for arg in sys.argv[1:] if arg != "--speak"]
    print((__doc__ or "").split("\n\n")[0] + "\n")
    if speak:
        asyncio.run(hear(texts or WRITTEN))
        sys.exit()
    for text in texts or WRITTEN:
        show(phonon(), text)
    if not texts:
        print("An application's own words, added as a stage of its own:\n")
        tools = "Run nvpmodel to choose MAXN_SUPER, then watch tegrastats."
        print("  Without it, the names are left to the speech model, and the mode is spelled as a code:")
        show(phonon(), tools)
        print("  With it:")
        show(phonon(words=[Stage("jetson words", jetson_words)]), tools)

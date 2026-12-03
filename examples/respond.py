"""Respond: the same loop as repeat.py, with a different application in the middle.

The library hears and speaks; what to say is the application's. Here the application is a few rules: ask it
the time, the date, or how it is. Only `respond` differs from repeat.py; nothing else changes. Its answers
are written as people write ("It's 10:30 a.m.") and spoken as people say them ("ten thirty A.M."), because
speaking normalizes every sentence: the application never has to write for a speech model.

It listens and speaks through PipeWire's echo canceller (echo_problem.py shows why), so a loudspeaker works
as well as headphones. Speaking over it comes with barge-in (barge_in.py); here what you say while it speaks
is heard once it has finished.

Run it:  uv run examples/respond.py
Choose devices by part of their name:  ... --microphone shure --speaker displayport
Record it, to show later:  ... --record demo.wav  (a stereo WAV: you on the left, it on the right)
(start the speech servers first: setups/local.sh start)
"""

import argparse
import asyncio
import re
import sys
from datetime import datetime

from _terminal import captions, not_heard, note, you  # how the examples show a conversation

from speech_basis.echo_cancel import EchoCancellation, EchoCancellationError
from speech_basis.hearing.asr import ParakeetASR
from speech_basis.hearing.hearing import Hearing
from speech_basis.hearing.vad import SileroProfile, SileroVAD, VadUnavailable
from speech_basis.recording import Recording
from speech_basis.servers import PARAKEET, PHONON, ServerUnavailable, check
from speech_basis.speaking.speaking import Speaking
from speech_basis.speaking.tts import PhononTTS


def respond(line: str) -> str:
    """The application: a few rules about the time, the date and how it is."""
    now, asked = datetime.now(), line.lower()
    if re.search(r"\btime\b", asked):
        return f"It's {now:%-I:%M} {'a.m.' if now.hour < 12 else 'p.m.'}"
    if re.search(r"\b(date|day)\b", asked):
        return f"Today is {now:%A}, {now:%-m/%-d/%Y}."
    if re.search(r"\bhow are you\b", asked):
        return "I'm well, thanks. My CPU is at 41°C and I've used 6.4 GB of memory."
    return f'I heard "{line}", but I only know the time, the date, and how I am.'


def microphone_health(state: str, detail: str) -> None:
    """Hearing watches the microphone: say when it is muted, stalls, or comes back."""
    note(f"  [microphone {state}: {detail}]")


async def main(microphone: str | None, speaker: str | None, record: str | None) -> None:
    try:
        await check(PARAKEET)
        await check(PHONON)
        vad = SileroVAD(profile=SileroProfile(end_silence_ms=300))
    except (ServerUnavailable, VadUnavailable) as error:
        sys.exit(str(error))
    try:
        async with EchoCancellation(microphone, speaker) as aec:
            await converse(aec, vad, record)
    except EchoCancellationError as error:
        sys.exit(str(error))


async def converse(aec: EchoCancellation, vad: SileroVAD, record: str | None) -> None:
    """Hear through the echo canceller's microphone and speak through its speaker, a line at a time."""
    microphone, speaker = aec.microphone(), aec.speaker()
    async with (
        Recording(record, microphone, speaker),  # with no file named, it records nothing
        Hearing(
            microphone, vad, ParakeetASR(), on_health=microphone_health, on_recognition_error=not_heard
        ) as hearing,
        Speaking(speaker, PhononTTS()) as speaking,
    ):
        if record:
            print(f"Recording to {record}: you on the left, it on the right.\n")
        print(f"Listening on {microphone.description}. Ask the time, the date, or how it is. Ctrl-C stops.\n")
        async for heard in hearing:
            you(f"  heard     {heard.text}")
            await speaking.say(respond(heard.text), on_sentence=captions("  answered  ", said_as=True))
            print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--microphone", help="part of the microphone's name (default: PipeWire's default)")
    parser.add_argument("--speaker", help="part of the speaker's name (default: PipeWire's default)")
    parser.add_argument("--record", metavar="FILE", help="record the conversation to FILE, a stereo WAV")
    arguments = parser.parse_args()
    try:
        asyncio.run(main(arguments.microphone, arguments.speaker, arguments.record))
    except KeyboardInterrupt:
        print()

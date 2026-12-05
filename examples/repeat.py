"""Repeat: the whole loop. It hears what you say, and says it back.

    microphone -> utterances -> text -> filled pauses removed -> (the application) -> sentences -> normalized
    -> speech -> speaker

Here the application is the simplest there is: it says back what it heard. Everything else is the library.
After each line it shows the two delays the library adds: hearing (from the end of your speech to the line)
and speaking (from the sentence to its first sound). The rest of the wait is the application's.

It listens and speaks through PipeWire's echo canceller (echo_problem.py shows why), so a loudspeaker works
as well as headphones. Speaking over it comes with barge-in (barge_in.py); here what you say while it speaks
is heard once it has finished.

Run it:  uv run examples/repeat.py
Choose devices by part of their name:  ... --microphone shure --speaker displayport
Record it, to show later:  ... --record demo.wav  (a stereo WAV: you on the left, it on the right)
(start the speech servers first: setups/local.sh start)
"""

import argparse
import asyncio
import sys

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
    """The application: what to say to ``line``. Here, the line itself."""
    return line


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
        async with EchoCancellation(microphone, speaker, on_change=lambda said: note(f"  [{said}]")) as aec:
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
        print(f"Listening on {microphone.description}. Say something; it says it back. Ctrl-C stops.\n")
        async for heard in hearing:
            you(f"  heard  {heard.text}")
            spoken = await speaking.say(respond(heard.text), on_sentence=captions("  said   "))
            if spoken.first_sound_seconds is not None:  # None: nothing was said
                hearing_ms, speaking_ms = 1000 * heard.hearing_seconds, 1000 * spoken.first_sound_seconds
                note(f"         hearing {hearing_ms:.0f} ms, speaking {speaking_ms:.0f} ms\n")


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

"""Barge-in: talk over it, and it stops to listen.

People interrupt. A spoken application that must finish every sentence before it hears anything is hard to
talk to. With barge-in, hearing listens while the application speaks. When someone may be talking, it lowers
its voice; once they clearly are (160 ms of speech), it stops at once, and what they said, from just before
their first word, is the next line. It also knows how much of its own reply was heard, which a conversation's
history needs: the rest was never said, as far as the listener knows.

It needs echo cancellation (echo_problem.py): without it, the application's own voice would interrupt it.

It reads a long passage. Talk over it whenever you like: say "wait", or ask something.

Run it:  uv run examples/barge_in.py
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
from speech_basis.speaking.speaking import Speaking, Spoken
from speech_basis.speaking.tts import PhononTTS

PASSAGE = (
    "Treasure Island was built between 1936 and 1937, from mud dredged out of the bay. It was made for the "
    "1939 Golden Gate International Exposition, a world's fair that ran for two seasons. After the fair, "
    "the Navy took it over, and used it as a base for more than fifty years. Today it is a neighborhood of "
    "San Francisco, with a view of the city that is hard to beat. The bridge beside it carries over 260,000 "
    "cars a day."
)


def show(spoken: Spoken) -> None:
    """After speaking: whether it was talked over, and how much of the last sentence you heard."""
    if not spoken.interrupted:
        note("    (it finished: nobody talked over it)\n")
        return
    heard = sum(sentence.heard_seconds for sentence in spoken.sentences)
    last = next((s for s in reversed(spoken.sentences) if s.heard_seconds > 0), None)
    cut = (
        f"; the last sentence cut off {last.heard_seconds / last.seconds:.0%} of the way through"
        if last
        else ""
    )
    note(f"    [interrupted after {heard:.1f} s{cut}]")


async def converse(aec: EchoCancellation, vad: SileroVAD, record: str | None) -> None:
    microphone, speaker = aec.microphone(), aec.speaker()
    async with (
        Recording(record, microphone, speaker),  # with no file named, it records nothing
        Hearing(microphone, vad, ParakeetASR(), on_recognition_error=not_heard) as hearing,
        Speaking(speaker, PhononTTS(), hearing=hearing) as speaking,
    ):
        if record:
            print(f"Recording to {record}: you on the left, it on the right.\n")
        print(f"Listening on {microphone.description}. Talk over it whenever you like; Ctrl-C stops.\n")
        note("  speaking: the passage")
        show(await speaking.say(PASSAGE, on_sentence=captions("    "), barge_in=True))
        async for heard in hearing:
            you(f"\n  you said: {heard.text}\n")
            note("  speaking: an answer, then the passage again")
            answer = f"You said: {heard.text} Now, where was I? {PASSAGE}"
            show(await speaking.say(answer, on_sentence=captions("    "), barge_in=True))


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

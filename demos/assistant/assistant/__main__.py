"""A spoken assistant: Speech Basis for hearing and speaking, a local language model for what to say.

    you speak -> Hearing -> a line -> the model, with the conversation so far -> its reply, as it is written
              -> Speaking, sentence by sentence, while it is still being written -> the speaker

This is what an application built on Speech Basis looks like. The library hears and speaks; everything in
this file and beside it is the application's: the model client, the conversation's memory, the prompt. Talk
over a reply and it stops; the conversation then remembers only what you heard of it.

    uv run python -m assistant [--microphone shure] [--speaker displayport] [--record demo.wav]
(start the speech servers and the model first: setups/local.sh start, then setups/llm.sh start)
"""

import argparse
import asyncio
import sys

from speech_basis.echo_cancel import EchoCancellation, EchoCancellationError
from speech_basis.hearing.asr import ParakeetASR
from speech_basis.hearing.hearing import Heard, Hearing
from speech_basis.hearing.vad import SileroProfile, SileroVAD, VadUnavailable
from speech_basis.recording import Recording
from speech_basis.servers import PARAKEET, PHONON, Server, ServerUnavailable, check
from speech_basis.speaking.speaking import Speaking, Spoken
from speech_basis.speaking.tts import PhononTTS

from .chat import BASE_URL, START, ChatClient, LLMError, served, settings_for
from .conversation import Conversation
from .terminal import captions, not_heard, note, you

SYSTEM = (
    "You are a voice assistant talking with a person in the room. Everything you say is spoken aloud by a "
    "text-to-speech voice, so reply in plain conversational sentences, with no lists, headings, emoji, or "
    "other formatting. Keep replies short, usually one to three sentences, unless the person asks for more. "
    "Be friendly and calm. If you do not know something, say so briefly. You cannot see, and you cannot "
    "take actions: you can only talk."
)


def show(heard: Heard, spoken: Spoken, chat: ChatClient) -> None:
    """After a reply, which was shown sentence by sentence as it was spoken: how it ended, and its timing."""
    if spoken.interrupted:
        note("             [you talked over it]")
    if spoken.first_sound_at is None:
        return
    to_sound = spoken.first_sound_at - heard.speech_ended_at
    model = chat.last.first_token_ms or 0
    note(
        f"             {to_sound:.2f} s from the end of your speech to its first sound: hearing "
        f"{heard.hearing_seconds:.2f} s, the model's first words {model / 1000:.2f} s, then speaking\n"
    )


async def converse(aec: EchoCancellation, vad: SileroVAD, chat: ChatClient, record: str | None) -> None:
    conversation = Conversation(SYSTEM)
    microphone, speaker = aec.microphone(), aec.speaker()
    async with (
        Recording(record, microphone, speaker),  # with no file named, it records nothing
        Hearing(microphone, vad, ParakeetASR(), on_recognition_error=not_heard) as hearing,
        Speaking(speaker, PhononTTS(), hearing=hearing) as speaking,
    ):
        if record:
            print(f"Recording to {record}: you on the left, the assistant on the right.\n")
        print(f"{chat.settings.label} is answering. Listening on {microphone.description}.")
        print("Talk to it; talk over it; Ctrl-C stops.\n")
        async for heard in hearing:
            you(f"  you:       {heard.text}")
            try:
                text = chat.stream(conversation.messages(heard.text))
                spoken = await speaking.say(text, on_sentence=captions("  assistant: "), barge_in=True)
            except LLMError as error:
                note(f"  ({error})\n")
                continue
            conversation.add(heard.text, spoken.heard_text)
            show(heard, spoken, chat)


async def main(microphone: str | None, speaker: str | None, record: str | None) -> None:
    try:
        for server in (PARAKEET, PHONON, Server("The language model", BASE_URL.removesuffix("/v1"), START)):
            await check(server)
        settings = settings_for(await served())
        vad = SileroVAD(profile=SileroProfile(end_silence_ms=300))
    except (ServerUnavailable, VadUnavailable) as error:
        sys.exit(str(error))
    try:
        async with EchoCancellation(microphone, speaker) as aec, ChatClient(settings) as chat:
            await converse(aec, vad, chat, record)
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

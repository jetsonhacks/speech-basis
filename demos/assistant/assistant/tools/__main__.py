"""A spoken assistant with tools: step one's assistant, now able to look things up before it answers.

    you speak -> Hearing -> a line -> the model, offered the tools -> its reply, as it is written
                                                 -> or a tool call -> the tool -> the model, with its result
              -> Speaking, sentence by sentence -> the speaker

Only three things differ from step one (assistant/__main__.py): the prompt says what the tools are for, the
reply comes from `reply`, which runs the tools the model asks for, and each turn shows which ran and what
they cost. Hearing, speaking, barge-in and the conversation's memory are as they were. The tools: the date
and time, the weather (Open-Meteo, free, no key), a calculator, unit conversion, and this Jetson, through
NVIDIA's jetson-device-skills.

    uv run python -m assistant.tools [--location "Pasadena, California"] [--microphone shure] [--speaker ...]
                                     [--record demo.wav]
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

from ..chat import BASE_URL, START, ChatClient, LLMError, served, settings_for
from ..conversation import Conversation
from ..terminal import captions, not_heard, note, you
from . import Tool, tools
from .reply import Turn, Used, reply

# Each sentence was measured with the evaluation (evaluate.py), on both models; the README's "Step two" tells
# what each one changed, and what the wordings that failed did. Shorter than step one's prompt on purpose: a
# small model loses the tools among instructions about style. Change a word, and run the evaluation again.
SYSTEM = (
    "You are a voice assistant. Everything you say is spoken aloud, so reply in one to three short sentences "
    "with no formatting. Use your tools for the date and time, the weather, all arithmetic, even easy sums, "
    "converting units, and this computer, an NVIDIA Jetson. From what a tool returns, say only the part that "
    "was asked. Answer everything else yourself: questions, stories, jokes, ideas and conversation. Do not "
    "end by offering other things you can do. What you hear was transcribed from speech, so a word that "
    "seems wrong may be one that sounds like it."
)


def system(location: str | None) -> str:
    """The prompt, with where here is. Told in the prompt, the model used it for "the weather" 20 times in 20;
    told only in the weather tool's description, 3 in 20: it asked where the person was instead."""
    if location:
        return f"{SYSTEM} You are in {location}; the weather tool knows every other place too."
    return f"{SYSTEM} You do not know where you are: for the weather, ask for a place."


def tool_used(used: Used) -> None:
    """A tool the reply ran, shown as soon as it returned."""
    failed = f"  ({used.result['error']})" if "error" in used.result else ""
    note(f"  tool:      {used.name} {used.arguments or '{}'}, {used.seconds:.2f} s{failed}")


def show(heard: Heard, spoken: Spoken, chat: ChatClient, turn: Turn) -> None:
    """After a reply, which was shown sentence by sentence as it was spoken: how it ended, and its timing."""
    if spoken.interrupted:
        note("             [you talked over it]")
    if spoken.first_sound_at is None:
        return
    to_sound = spoken.first_sound_at - heard.speech_ended_at
    if turn.acknowledged:
        note(
            f"             {to_sound:.2f} s from the end of your speech to its first sound "
            "(the acknowledgment)"
        )
    if turn.used and turn.last_asked_at is not None:
        answered = chat.last.first_token_ms or 0
        to_answer = turn.last_asked_at + answered / 1000 - heard.speech_ended_at
        note(
            f"             {to_answer:.2f} s to the answer's first words: hearing "
            f"{heard.hearing_seconds:.2f} s, then the model asking for a tool and the tool, "
            f"then {answered / 1000:.2f} s to write again\n"
        )
    else:
        first_words = (chat.last.first_token_ms or 0) / 1000
        note(
            f"             {to_sound:.2f} s from the end of your speech to its first sound: hearing "
            f"{heard.hearing_seconds:.2f} s, the model's first words {first_words:.2f} s, then speaking\n"
        )


async def converse(
    aec: EchoCancellation,
    vad: SileroVAD,
    chat: ChatClient,
    available: list[Tool],
    location: str | None,
    record: str | None,
) -> None:
    conversation = Conversation(system(location))
    microphone, speaker = aec.microphone(), aec.speaker()
    async with (
        Recording(record, microphone, speaker),  # with no file named, it records nothing
        Hearing(microphone, vad, ParakeetASR(), on_recognition_error=not_heard) as hearing,
        Speaking(speaker, PhononTTS(), hearing=hearing) as speaking,
    ):
        if record:
            print(f"Recording to {record}: you on the left, the assistant on the right.\n")
        print(
            f"{chat.settings.label} is answering, with tools: {', '.join(tool.name for tool in available)}."
        )
        print(f"Listening on {microphone.description}. Talk to it; talk over it; Ctrl-C stops.\n")
        async for heard in hearing:
            you(f"  you:       {heard.text}")
            turn = Turn(report=tool_used)
            try:
                text = reply(chat, conversation.messages(heard.text), available, turn)
                spoken = await speaking.say(text, on_sentence=captions("  assistant: "), barge_in=True)
            except LLMError as error:
                note(f"  ({error})\n")
                continue
            conversation.add(heard.text, spoken.heard_text, turn.steps)  # and the tools it took
            show(heard, spoken, chat, turn)


async def main(microphone: str | None, speaker: str | None, location: str | None, record: str | None) -> None:
    try:
        for server in (PARAKEET, PHONON, Server("The language model", BASE_URL.removesuffix("/v1"), START)):
            await check(server)
        settings = settings_for(await served())
        vad = SileroVAD(profile=SileroProfile(end_silence_ms=300))
    except (ServerUnavailable, VadUnavailable) as error:
        sys.exit(str(error))
    if location is None:
        print('No --location given: "the weather" will need a place named.\n')
    try:
        async with EchoCancellation(microphone, speaker) as aec, ChatClient(settings) as chat:
            await converse(aec, vad, chat, tools(location), location, record)
    except EchoCancellationError as error:
        sys.exit(str(error))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--location", help='where "here" is, for the weather: "Pasadena, California"')
    parser.add_argument("--microphone", help="part of the microphone's name (default: PipeWire's default)")
    parser.add_argument("--speaker", help="part of the speaker's name (default: PipeWire's default)")
    parser.add_argument("--record", metavar="FILE", help="record the conversation to FILE, a stereo WAV")
    arguments = parser.parse_args()
    try:
        asyncio.run(main(arguments.microphone, arguments.speaker, arguments.location, arguments.record))
    except KeyboardInterrupt:
        print()

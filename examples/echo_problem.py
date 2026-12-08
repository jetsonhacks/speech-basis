"""The echo problem: with a loudspeaker, the microphone hears the speaker, and so hears itself.

A spoken application plays its voice through a speaker, and its microphone is listening the whole time. In a
room, the microphone hears that voice too, and nothing in the audio says it is not a person's. Even an echo
too quiet to be recognized as words can be loud enough for voice activity detection to call it speech, and
that is enough to start an utterance, or to stop the application mid-sentence as if someone had spoken.

This plays a sentence through the speaker while recording the microphone, then shows how loud the
microphone was while it played, whether voice activity detection heard speech, and what speech recognition
made of it: first with the plain microphone, then through PipeWire's echo canceller, which knows what was
played and takes it out. Stay quiet while it runs.

This needs a loudspeaker. A headset's microphone cannot hear its earpiece, so there is no echo to show.

Run it:  uv run examples/echo_problem.py
Choose devices by part of their name:  ... examples/echo_problem.py --speaker built-in --microphone usb
(start the speech servers first: setups/local.sh start)
"""

import argparse
import asyncio
import sys
from dataclasses import dataclass

import numpy as np

from speech_basis import pipewire
from speech_basis.echo_cancel import EchoCancellation, on_one_device
from speech_basis.hearing.asr import ParakeetASR
from speech_basis.hearing.microphone import Microphone
from speech_basis.hearing.vad import SileroVAD, VadUnavailable
from speech_basis.servers import PARAKEET, PHONON, ServerUnavailable, check
from speech_basis.speaking.speaker import PipeWireSpeaker
from speech_basis.speaking.speaking import Speaking
from speech_basis.speaking.tts import PhononTTS

SENTENCE = "The quick brown fox jumps over the lazy dog, and then it runs back home again."


@dataclass
class Overheard:
    room_db: float  # the microphone's level before the sentence: the room alone
    speaking_db: float  # its level while the sentence played
    utterances: int  # what voice activity detection called speech
    words: list[str]  # what speech recognition made of it


def level_db(pcm: bytes) -> float:
    """The RMS level of 16-bit ``pcm``, in dBFS (0 is full scale; a quiet room is around -60)."""
    samples = np.frombuffer(pcm, "<i2").astype(np.float64) / 32768
    return float(20 * np.log10(np.sqrt(np.mean(samples**2)) + 1e-9))


async def overheard(microphone: Microphone, speaker: PipeWireSpeaker, vad: SileroVAD) -> Overheard:
    """Play the sentence on ``speaker`` while recording ``microphone``; what was heard in the recording."""
    recording = bytearray()

    async def record():
        while piece := await microphone.read():
            recording.extend(piece)

    async with microphone, Speaking(speaker, PhononTTS()) as speaking:
        recorder = asyncio.create_task(record())
        await asyncio.sleep(1.0)
        quiet = len(recording)
        await speaking.say(SENTENCE)
        await asyncio.sleep(1.0)  # the echo's tail, and the end-of-utterance silence
        recorder.cancel()
    utterances = vad.segmenter().feed(bytes(recording))
    async with ParakeetASR() as asr:
        words = [(await asr.transcribe(utterance.pcm)).text for utterance in utterances]
    room, played = bytes(recording[:quiet]), bytes(recording[quiet:])
    return Overheard(level_db(room), level_db(played), len(utterances), words)


def show(label: str, heard: Overheard) -> None:
    print(f"{label}:")
    print(f"  level while it spoke   {heard.speaking_db:5.1f} dBFS  (the room alone: {heard.room_db:5.1f})")
    if not heard.utterances:
        print("  voice activity         no speech\n")
        return
    print(f"  voice activity         speech: {heard.utterances} utterance(s), as if someone had spoken")
    for text in heard.words:
        print(f"  speech recognition     {text or '(too quiet to make out words)'}")
    print()


async def main(wanted_microphone: str | None, wanted_speaker: str | None) -> None:
    try:
        await check(PARAKEET)
        await check(PHONON)
        vad = SileroVAD()
    except (ServerUnavailable, VadUnavailable) as error:
        sys.exit(str(error))
    graph = await asyncio.to_thread(pipewire.nodes)  # pw-dump takes a moment: off the event loop
    microphone = pipewire.find(graph, wanted_microphone, "Audio/Source") if wanted_microphone else None
    speaker = pipewire.find(graph, wanted_speaker, "Audio/Sink") if wanted_speaker else None
    microphone, speaker = (
        microphone or pipewire.default_source(graph),
        speaker or pipewire.default_sink(graph),
    )
    if not microphone or not speaker:
        sys.exit("No microphone or speaker matches; `wpctl status` lists them.")
    print(f"Microphone: {pipewire.description(graph, microphone)}")
    print(f"PipeWireSpeaker:    {pipewire.description(graph, speaker)}\n")
    if on_one_device(graph, microphone, speaker):
        print(
            "These are one device, a headset: its microphone cannot hear its earpiece, so there is no echo."
        )
        print("Choose a loudspeaker with --speaker (part of its name, as `wpctl status` lists it).")
        return
    print(f'Playing: "{SENTENCE}" Stay quiet.\n')
    show("Without echo cancellation", await overheard(Microphone(microphone), PipeWireSpeaker(speaker), vad))
    async with EchoCancellation(microphone, speaker) as aec:
        show("With echo cancellation", await overheard(aec.microphone(), aec.speaker(), vad))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hear the echo problem, and echo cancellation's answer.")
    parser.add_argument("--microphone", help="part of the microphone's name (default: PipeWire's default)")
    parser.add_argument("--speaker", help="part of the speaker's name (default: PipeWire's default)")
    arguments = parser.parse_args()
    try:
        asyncio.run(main(arguments.microphone, arguments.speaker))
    except KeyboardInterrupt:
        print()

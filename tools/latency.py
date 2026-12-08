"""Measure the library's own two delays on this machine, with the real models (servers must be running).

    hearing:  the end of speech -> its line is ready (the end-of-utterance silence, then Parakeet)
    speaking: a whole sentence is ready -> its first speech goes to the speaker (once 200 ms are in hand)

What an application does between them is its own and is not counted. Hearing is measured on Phonon's speech
played in as a microphone would deliver it, in real time; speaking writes to a file, so nothing is played.

    uv run python -m tools.latency [--end-silence-ms 300] [--rounds 5]
"""

import argparse
import asyncio
import statistics
import tempfile
from pathlib import Path

from speech_basis.hearing.asr import ParakeetASR
from speech_basis.hearing.hearing import Hearing
from speech_basis.hearing.vad import SileroProfile, SileroVAD
from speech_basis.speaking.speaker import PipeWireSpeaker
from speech_basis.speaking.speaking import Speaking
from speech_basis.speaking.tts import PhononTTS
from tools.played_in import microphone_playing, spoken_16k

LINES = [
    "Please turn on the kitchen lights.",
    "What is the weather like tomorrow?",
    "Remind me to call my sister at noon.",
    "How long will it take to get there?",
    "Play some quiet music in the living room.",
]


async def hearing_delays(end_silence_ms: int, folder: Path) -> list[float]:
    gap = bytes(2 * 16000)  # a second of silence between lines
    async with PhononTTS() as tts:
        audio = gap + b"".join([await spoken_16k(tts, line) + gap for line in LINES])
    path = folder / "microphone.pcm"
    path.write_bytes(audio)
    microphone = microphone_playing(path)
    vad = SileroVAD(profile=SileroProfile(end_silence_ms=end_silence_ms))
    async with Hearing(microphone, vad, ParakeetASR()) as hearing:
        return [heard.hearing_seconds async for heard in hearing]


async def speaking_delays(folder: Path) -> list[float]:
    speaker = PipeWireSpeaker(command=["sh", "-c", f"cat > {folder / 'speaker.pcm'}"])
    async with Speaking(speaker, PhononTTS()) as speaking:
        delays = [(await speaking.say(line)).first_sound_seconds for line in LINES]
    return [delay for delay in delays if delay is not None]


def summary(name: str, values: list[float]) -> str:
    ms = sorted(1000 * value for value in values)
    median = statistics.median(ms)
    return f"{name:9} median {median:4.0f} ms   lowest {ms[0]:4.0f}   highest {ms[-1]:4.0f}   n={len(ms)}"


async def main() -> None:
    parser = argparse.ArgumentParser(description="Measure the library's hearing and speaking delays.")
    parser.add_argument("--end-silence-ms", type=int, default=500)
    parser.add_argument("--rounds", type=int, default=3, help="times through the five lines")
    args = parser.parse_args()
    hearing, speaking = [], []
    with tempfile.TemporaryDirectory() as directory:
        for _ in range(args.rounds):
            hearing += await hearing_delays(args.end_silence_ms, Path(directory))
            speaking += await speaking_delays(Path(directory))
    print(f"end silence {args.end_silence_ms} ms")
    print(summary("hearing", hearing))
    print(summary("speaking", speaking))


if __name__ == "__main__":
    asyncio.run(main())

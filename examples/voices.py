"""Voices: what a speech model can speak in, as data an application can choose from.

A speech model comes with a catalog of its voices, and each says what it is: an accent, a gender, an age, and
a few words about how it sounds. The library reads that catalog into voices of one shape, whatever the
model, so an application can list them, show them as it likes, or pick one by what a person asks for ("a
British voice", "something like a pirate") without knowing how one model happens to name its voices.

This lists Phonon's voices, grouped as an application might show them; a voice's name is what it is asked
for by. Give names to hear each say a line, in turn.

Run it:  uv run examples/voices.py
Hear some:  uv run examples/voices.py Zoey "Captain Silas Blackwater"
(set the models up first: setups/local.sh setup; to hear them, start the servers: setups/local.sh start)
"""

import asyncio
import sys

from speech_basis.servers import PHONON, ServerUnavailable, check
from speech_basis.speaking.speaker import default_speaker
from speech_basis.speaking.speaking import Speaking
from speech_basis.speaking.tts import PhononTTS, TTSError
from speech_basis.speaking.voices import Voice, Voices, phonon_voices


def kind(voice: Voice) -> str:
    """How this example groups a voice: "American female", or "Character" for one with no accent."""
    return f"{voice.accent} {voice.gender}".strip() if voice.accent else "Character"


def show(voices: Voices) -> None:
    print(f"{len(voices)} voices for {voices.model}:\n")
    kinds: dict[str, list[Voice]] = {}
    for voice in voices:
        kinds.setdefault(kind(voice), []).append(voice)
    for name, members in kinds.items():
        print(f"{name}")
        for voice in members:
            about = ". ".join(part for part in (voice.age, voice.description) if part)
            print(f"  {voice.name:26} {about[:80] + ('…' if len(about) > 80 else '')}")
        print()


async def hear(voices: Voices, names: list[str]) -> None:
    found = {name: voices.get(name) for name in names}
    chosen = [voice for voice in found.values() if voice is not None]
    if len(chosen) < len(found):  # a name not in the catalog: say which, and hear none
        sys.exit(f"No voice named {', '.join(name for name, voice in found.items() if voice is None)}.")
    try:
        await check(PHONON)
    except ServerUnavailable as error:
        sys.exit(str(error))
    tts = PhononTTS()
    async with Speaking(default_speaker(), tts) as speaking:
        for voice in chosen:
            tts.voice = voice.id  # asked for by its name, as the catalog has it
            print(f"{voice.name}: {kind(voice)}")
            try:
                await speaking.say(f"Hello, I'm {voice.name}.")
            except TTSError as error:  # a server set up before voices were asked for by name, say
                sys.exit(f"{error}. Is {PHONON.name} at {PHONON.url} the one setups/local.sh starts?")


def main(names: list[str]) -> None:
    try:
        voices = phonon_voices()
    except FileNotFoundError as error:
        sys.exit(str(error))
    show(voices)
    if names:
        asyncio.run(hear(voices, names))


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except KeyboardInterrupt:
        print()

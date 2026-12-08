"""How speech recognition writes a wake word: try candidate names before choosing one.

Parakeet writes what it hears as the words it knows. A common name comes back as itself; an unusual one is
often written as a more common word that sounds like it, and differently from one voice to the next. That
belongs to the speech recognition model, not to the name, so try names with the model you will use, and
again whenever it changes.

Phonon says each name in a few phrases and voices; Parakeet writes them down. For each name it shows how the
name was written, whether `WakeWord` caught each line, and the ``spellings=`` that would catch the rest.
With --listen it hears you say the first name instead, as many times as you like; Ctrl-C ends it.

    uv run python -m tools.wake_names Juniper Rosemary Atlas [--voices 4]
    uv run python -m tools.wake_names Juniper --listen
(start the speech servers first: setups/local.sh start)
"""

import argparse
import asyncio
import re
import sys
from collections import Counter
from collections.abc import Iterable

from speech_basis.hearing.asr import ASRError, ParakeetASR
from speech_basis.hearing.hearing import Hearing
from speech_basis.hearing.microphone import default_microphone
from speech_basis.hearing.vad import SileroVAD, VadUnavailable
from speech_basis.hearing.wake import WakeWord
from speech_basis.servers import PARAKEET, PHONON, ServerUnavailable, check
from speech_basis.speaking.tts import PhononTTS
from speech_basis.speaking.voices import Voice, phonon_voices
from tools.played_in import spoken_16k

PHRASES = ["{}.", "Hey {}, what time is it?", "{}, turn on the lights.", "Okay {}, what's the weather like?"]
SHOWN = 5  # missed lines shown for each name
QUIET = bytes(2 * 16000 * 3 // 10)  # 0.3 s of silence on each side, as a microphone would have it


def _words(text: str) -> list[str]:
    return re.findall(r"[\w'’-]+", text.casefold())


def written_as(phrase: str, name: str, text: str) -> str | None:
    """How ``text`` wrote the name in ``phrase``: the words left once the phrase's own are taken away."""
    before, after = (_words(part) for part in phrase.split("{}"))
    heard = _words(text)
    if heard[: len(before)] != before or (after and heard[-len(after) :] != after):
        return None  # the rest of the phrase was heard differently too: show the whole line
    left = heard[len(before) : len(heard) - len(after)]
    return " ".join(left) or None


def spread(voices: Iterable[Voice], count: int) -> list[str]:
    """``count`` voices' ids, taken in turn from each kind (American female, British male, a character...)."""
    kinds: dict[tuple[str, str], list[str]] = {}
    for voice in voices:
        kinds.setdefault((voice.accent, voice.gender), []).append(voice.id)
    turns = [
        kind[i]
        for i in range(max(map(len, kinds.values()), default=0))
        for kind in kinds.values()
        if i < len(kind)
    ]
    return turns[:count]


async def sample(names: list[str], voice_count: int) -> None:
    async with PhononTTS() as tts, ParakeetASR() as asr:
        voices = spread(phonon_voices(), voice_count)
        for name in names:
            forms, missed, caught = Counter(), [], 0
            wake = WakeWord(name)
            for voice in voices:
                tts.voice = voice
                for phrase in PHRASES:
                    pcm = await spoken_16k(tts, phrase.format(name))
                    text = (await asr.transcribe(QUIET + pcm + QUIET)).text
                    form = written_as(phrase, name, text)
                    if wake.prompt(text) is not None:
                        caught += 1
                    else:
                        missed.append((text, voice))
                    forms[(form or "?", wake.prompt(text) is not None)] += 1
            report(name, forms, missed, caught, len(voices) * len(PHRASES))


def report(name: str, forms: Counter, missed: list, caught: int, total: int) -> None:
    print(f"\n{name}: caught {caught} of {total} lines")
    print(f"  {'written as':24} times  caught")
    for (form, was_caught), times in forms.most_common():
        print(f"  {form:24} {times:5}  {'yes' if was_caught else 'no'}")
    for text, voice in missed[:SHOWN]:
        print(f'  missed: "{text}"  ({voice})')
    if len(missed) > SHOWN:
        print(f"  ... and {len(missed) - SHOWN} more")
    add = sorted({form for (form, was_caught) in forms if not was_caught and form != "?"})
    if add:
        print(f"  to catch them:  WakeWord({name!r}, spellings={add!r})")
    if not caught:
        print("  Parakeet does not hear this name as itself; a name it knows will be more reliable.")


async def listen(name: str) -> None:
    """Hear you say the name; show how each line was written and whether it was caught."""
    wake, forms = WakeWord(name), Counter()

    def not_heard(error: ASRError) -> None:
        print(f"  [not heard: {error}]")

    hearing = Hearing(
        default_microphone(),
        SileroVAD(),
        ParakeetASR(),
        wait_for_rest_ms=0,
        wake=wake,
        on_recognition_error=not_heard,
    )
    async with hearing:
        print(f'Say "{name}" at the start of a few lines, as you would to wake it. Ctrl-C ends.\n')
        try:
            async for heard in hearing:
                first = next((w for w in _words(heard.text) if w not in wake.lead_ins), "")
                forms[(first, bool(heard.addressed))] += 1
                print(f"  {'caught' if heard.addressed else 'missed'}  {heard.text}")
        except asyncio.CancelledError:
            pass
    missed = [(f'its first word was "{form}"', "you") for (form, was_caught) in forms if not was_caught]
    report(name, forms, missed, sum(n for (_, c), n in forms.items() if c), sum(forms.values()))


async def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("names", nargs="+", help="candidate wake words")
    parser.add_argument("--voices", type=int, default=4, help="how many of Phonon's voices say each name")
    parser.add_argument("--listen", action="store_true", help="say the first name yourself")
    args = parser.parse_args()
    try:
        await check(PARAKEET)
        if args.listen:
            SileroVAD()
        else:
            await check(PHONON)
    except (ServerUnavailable, VadUnavailable) as error:
        sys.exit(str(error))
    await (listen(args.names[0]) if args.listen else sample(args.names, args.voices))


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print()

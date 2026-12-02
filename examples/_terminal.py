"""How the examples show a conversation: what you said, what is said back as it is said, and notes.

What is said back appears sentence by sentence as each one's first sound plays, through speaking's
``on_sentence``: printed after `say` returns, it would come only once all of it had been heard. Each kind of
line has a color of its own, on a terminal only, and never with NO_COLOR set (no-color.org). The
assistant in demos/ has the same, in its own terminal.py: it uses the library as any outside program would,
and shares nothing with the examples.
"""

import os
import sys
from collections.abc import Callable

from speech_basis.hearing.asr import ASRError
from speech_basis.speaking.speaking import Sentence

COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR") and os.environ.get("TERM") != "dumb"
YOU, SAID, NOTE = "1;36", "32", "2"  # bold cyan, green, dim: ANSI's codes for them


def paint(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if COLOR else text


def you(text: str) -> None:
    """What you said, as it was heard."""
    print(paint(YOU, text), flush=True)


def note(text: str) -> None:
    """Something about the conversation, not part of it: a timing, the microphone's health."""
    print(paint(NOTE, text), flush=True)


def not_heard(error: ASRError) -> None:
    """An ``on_recognition_error`` for hearing: Parakeet could not recognize what was said (its server
    stopped, say), so say so, and go on listening."""
    note(f"  [not heard: {error}]")


def captions(label: str, said_as: bool = False) -> Callable[[Sentence], None]:
    """An ``on_sentence`` that shows each sentence as its first sound plays: the first after ``label``, the
    rest under it. With ``said_as``, a sentence normalized before it was spoken also shows how it was said."""
    first, under = True, " " * len(label)

    def show(sentence: Sentence) -> None:
        nonlocal first
        print(paint(SAID, f"{label if first else under}{sentence.text}"), flush=True)
        if said_as and sentence.said != sentence.text:
            note(f"{under}said as {sentence.said}")
        first = False

    return show

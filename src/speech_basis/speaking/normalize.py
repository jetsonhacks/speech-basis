"""Text normalization for speech: what the TTS engine is sent in place of the text as written.

A speech model says words well and symbols badly. "$3.50 at 10:30" is easy to read and hard to say, and how
it comes out depends on the model's guesses. Normalizing writes it the way it is said ("three dollars and
fifty cents at ten thirty") before the model sees it. Phonon's runtime normalizes too, but lightly: it leaves
most digits to the model and says ``1,500`` as "1 thousand 500". So Phonon gets a `Pipeline`: named stages,
each a plain function from text to text, run in order.

The order matters. The context stages run first (`context`): each rewrites something normt2s would misread
into a form it reads well (``24.6 W`` → ``24.6 watts``, ``4B parameters`` → ``4 billion parameters``,
``16:9`` after "ratio" → ``16 to 9``, a phone number into words), and leaves the numbers in it for normt2s.
Then normt2s (pinned at 0.7.0) says the numbers, dates, times, money, and units. The last stages tidy what it
leaves and what Phonon says badly: a unit word written with a capital (``Gigabytes``), any digit still
standing, a hyphenated number word (Phonon garbles ``twenty-ninth``), ``a m`` after a time (said ``A.M.``),
and a decimal's digits run together (joined by hyphens: ``point six-two-one-four``).

A pipeline takes whole sentences, never a model's tokens: a number can span two tokens ("4" + "2°C").
Speaking hands it one sentence at a time as `sentences.SentenceBuffer` cuts them, so this adds no waiting,
only the tens of microseconds a sentence takes. Only the text sent for synthesis changes: what was said is
kept, and shown, as it was written. `Pipeline.trace` shows what each stage changed. Needs the `english` extra.
"""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from . import context
from .numbers import cardinal, digits, normt2s, unit_words


@dataclass(frozen=True)
class Stage:
    """One step of a pipeline: its name, and the function from text to text that it applies."""

    name: str
    apply: Callable[[str], str]


class Pipeline:
    """``stages`` applied in order to each text."""

    def __init__(self, name: str, stages: Sequence[Stage]) -> None:
        self.name, self.stages = name, tuple(stages)

    def __call__(self, text: str) -> str:
        for stage in self.stages:
            text = stage.apply(text)
        return text

    def trace(self, text: str) -> list[tuple[str, str]]:
        """Each stage's name and the text after it; a stage that changed nothing is left out."""
        steps = []
        for stage in self.stages:
            after = stage.apply(text)
            if after != text:
                steps.append((stage.name, after))
            text = after
        return steps


def context_stages(ip_between: str = "dot") -> tuple[Stage, ...]:
    """The stages before normt2s: each rewrites what it would misread, leaving the numbers to it."""
    return (
        Stage("addresses", context.addresses),
        Stage("network", context.network_for(ip_between)),
        Stage("identifiers", context.identifiers),
        Stage("dates", context.dates),
        Stage("quantities", context.quantities),
        Stage("abbreviations", context.abbreviations),
    )


# --- after normt2s: what it leaves, and what Phonon says badly --------------------------------------


def lowercase_units(text: str) -> str:
    """ "16 Gigabytes" is said "16 gigabytes": a unit word mid-sentence loses its capital (Celsius keeps
    its own)."""
    return unit_words().sub(lambda m: m[1].lower(), text)


def _leftover(match: re.Match[str]) -> str:
    token = match[0]
    if token.isdigit():
        return cardinal(token) if len(token) < 7 else digits(token)
    return re.sub(r"\d+", lambda m: f" {digits(m[0])} ", token).strip()


def spell_digits(text: str) -> str:
    """Any digit normt2s left, in words: a number alone as a cardinal, a digit in a word one by one."""
    return re.sub(r"\s+", " ", re.sub(r"\b\w*\d\w*\b", _leftover, text)) if re.search(r"\d", text) else text


_NUMBER_HYPHEN = re.compile(
    r"\b(twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)-"
    r"(one|two|three|four|five|six|seven|eight|nine|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth)\b",
    re.IGNORECASE,
)


def unhyphenate_numbers(text: str) -> str:
    """``twenty-ninth`` as ``twenty ninth``: Phonon garbles a number word joined by a hyphen."""
    return _NUMBER_HYPHEN.sub(r"\1 \2", text)


_MERIDIEM = re.compile(  # after a time's last word, as normt2s writes it
    r"\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|\w+teen|\w+ty|hundred|o'clock) "
    r"([ap])(?: m\b\.?|\.m\.(?=\s|$))",  # a sentence's own full stop is A.M.'s
    re.IGNORECASE,
)


def spell_meridiem(text: str) -> str:
    """``a m`` / ``a.m.`` after a time as ``A.M.`` / ``P.M.``: Phonon mumbles the lone "a" of ``a m``, and
    says ``AM`` as the word "am". ``A.M.`` was chosen by ear."""
    return _MERIDIEM.sub(lambda match: f"{match[1]} {match[2].upper()}.M.", text)


_DECIMAL_DIGITS = re.compile(  # a number's "point", as normt2s writes it, and the digits after it
    r"\b((?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|\w+teen|\w+ty|hundred|thousand"
    r"|million|billion) point)((?: (?:zero|one|two|three|four|five|six|seven|eight|nine)){2,})\b",
    re.IGNORECASE,
)


def pause_decimal_digits(text: str) -> str:
    """The digits after a decimal point, two or more, joined by hyphens: ``point six-two-one-four``. Run
    together, some Phonon voices (Zoey) say ``point five two eight three`` so that it is heard as "point five
    hundred twenty eight three", and ``point six two`` as "point sixty two". Commas cured that but paused too
    long; hyphens were heard digit by digit in three voices (45 of 45) and are the quickest said."""
    return _DECIMAL_DIGITS.sub(lambda match: f"{match[1]} {'-'.join(match[2].split())}", text)


def phonon(words: Sequence[Stage] = ()) -> Pipeline:
    """English for Phonon: everything said in words, number words unhyphenated, AM and PM spelled out, and a
    decimal's digits said one by one.

    ``words`` are the application's own stages, for the names and terms of what it talks about ("nvpmodel"
    is "N V P model"). They run first, so the stages after them see ordinary text, and they may leave numbers
    for normt2s to say."""
    return Pipeline(
        "Phonon",
        [
            *words,
            *context_stages(),
            Stage("normt2s", normt2s()),
            Stage("unit case", lowercase_units),
            Stage("leftover digits", spell_digits),
            Stage("number hyphens", unhyphenate_numbers),
            Stage("meridiem", spell_meridiem),
            Stage("decimal digits", pause_decimal_digits),
        ],
    )

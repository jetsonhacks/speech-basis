"""How English digits, units and years are said in words: normt2s, and what this library adds to it.

normt2s (pinned at 0.7.0) is a rule-based English text normalizer: it says numbers, dates, times, money and
units in words. Both the stages before it (`context`) and after it (`normalize`) need its words for digits,
units and years, so they live here. Needs the `english` extra.
"""

import re
from collections.abc import Callable
from functools import cache

from normt2s import Normalizer

DIGITS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
MONTHS = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]
# What normt2s's lexicon lacks or pluralizes wrongly ("mile per hours"), as tools and models write it.
UNITS = (
    ("mph", "mile per hour", "miles per hour"),
    ("fps", "frame per second", "frames per second"),
    ("tokens/s", "token per second", "tokens per second"),
    ("tok/s", "token per second", "tokens per second"),
    ("GiB", "gibibyte", "gibibytes"),
    ("MiB", "mebibyte", "mebibytes"),
    ("TiB", "tebibyte", "tebibytes"),
)


def digits(number: str) -> str:
    """ "0142" is "zero one four two": every digit as a word."""
    return " ".join(DIGITS[int(digit)] for digit in number if digit.isdigit())


def spelled(token: str) -> str:
    """ "a1b2" is "A one B two": every letter and digit on its own, in words, underscores dropped.

    In words, so no later stage takes a spelled "1 B" for a byte."""
    return " ".join(char.upper() if char.isalpha() else DIGITS[int(char)] for char in token if char.isalnum())


def normt2s() -> Callable[[str], str]:
    """normt2s 0.7.0 with this library's units."""
    normalizer = Normalizer("en")
    for unit in UNITS:
        normalizer.add_unit(*unit)
    return normalizer.normalize


@cache
def _cardinals() -> Callable[[str], str]:
    return Normalizer("en").normalize


def cardinal(number: str) -> str:
    """ "42" is "forty-two": a whole number in words, as normt2s says it."""
    return _cardinals()(str(int(number)))


@cache
def year_words() -> Callable[[int], str]:
    """normt2s's way of saying a year: 1937 is "nineteen thirty-seven"."""
    return Normalizer("en").lang.year


@cache
def unit_symbols() -> str:
    """Every unit symbol normt2s or this library knows, as one regular expression's alternation, longest
    first."""
    lexicon = Normalizer("en").lexicon
    symbols = {*lexicon.units, *(unit[0] for unit in UNITS)}
    for base in lexicon.prefix_bases:  # prefixed ones too: kg, MHz, mW
        symbols |= {prefix + base for prefix in lexicon.prefixes}
    return "|".join(re.escape(symbol) for symbol in sorted(symbols, key=len, reverse=True))


@cache
def unit_nouns() -> frozenset[str]:
    """Every unit word ("meters", "watts"), in lower case."""
    lexicon = Normalizer("en").lexicon
    return frozenset(
        {word.lower() for word in lexicon.unit_nouns} | {word for unit in UNITS for word in unit[1:]}
    )


@cache
def unit_words() -> re.Pattern[str]:
    """A unit word written with a capital after another word: "16 Gigabytes"."""
    lexicon = Normalizer("en").lexicon
    words = {word for word in lexicon.unit_nouns if word.islower() and " " not in word}
    words |= {unit[2] for unit in UNITS} | {unit[1] for unit in UNITS}
    names = "|".join(sorted((re.escape(word.capitalize()) for word in words if " " not in word), key=len))
    return re.compile(rf"(?<=[\w,;:] )({names})\b")

"""The wake word: "Juniper, what time is it?" is said to the application; "I told Juniper" is not.

There is no keyword model. Speech recognition already turns everything said into text, so finding a name is
a text stage, like taking out filled pauses: a line is addressed when it begins with the name, and the rest
of the line is the prompt. It runs on the cleaned line, after filled pauses are removed.

Where the name may be, exactly: among the first ``within`` (four) words of the line, with nothing before it
but lead-ins ("so", "hey", "okay", ...) or the end of a sentence. Words are what spaces separate, punctuation
and all, so "Okay, so, hey, Juniper" has the name as its fourth word. A sentence before the name ("Thank
you. Juniper, ...") is allowed, because recognition often writes a sound in the room as a short sentence of
its own; words that run into the name ("I told Juniper ...") are not, nor is the name after four words.

How the name is spelled depends on the speech recognition model, not on the name. An unusual name is often
written as a more common word that sounds like it, and that is confusing the first time. So the match is
forgiving: the name, the ``spellings`` an application adds (see docs/setup.md for finding them), and near
spellings besides: a word at least ``similarity`` alike (0.8, as difflib measures it) that ends as the name
ends, so "Junipr" counts but "Junipers" does not, and "Rosemarie" counts for "Rosemary" (a vowel sound for
a vowel sound). Lead-ins are English; another language has its own.
"""

import difflib
import re
from collections.abc import Iterable
from dataclasses import dataclass, field

LEAD_INS = frozenset(
    {
        "so",
        "well",
        "and",
        "now",
        "hey",
        "hi",
        "hello",
        "there",
        "ok",
        "okay",
        "oh",
        "yo",
        "alright",
        "all",
        "right",
    }
)
WITHIN = 4  # the name is looked for among this many words at the start of the line
SIMILARITY = 0.8
_ENDS = (".", "!", "?", "…")
_MARKS = ".,!?:;-…\"'“”‘’()"
_VOWELS = "aeiouy"


def _word(token: str) -> str:
    return token.casefold().strip(_MARKS).removesuffix("'s").removesuffix("’s")


def _ends_alike(word: str, name: str) -> bool:
    """The same last letter, or a vowel sound for a vowel sound."""
    return word[-1:] == name[-1:] or (word[-1:] in _VOWELS and name[-1:] in _VOWELS)


@dataclass(frozen=True)
class WakeWord:
    """The name a line must begin with to be addressed, and the ways speech recognition may write it."""

    name: str
    spellings: Iterable[str] = ()  # how this ASR model was found to write the name (tools/wake_names.py)
    within: int = WITHIN
    similarity: float = SIMILARITY
    lead_ins: frozenset[str] = LEAD_INS
    _forms: tuple[tuple[str, ...], ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        forms = {tuple(_word(w) for w in spelling.split()) for spelling in [self.name, *self.spellings]}
        object.__setattr__(self, "spellings", tuple(self.spellings))
        object.__setattr__(self, "_forms", tuple(form for form in forms if form))

    def prompt(self, text: str) -> str | None:
        """What follows the name: None when ``text`` is not addressed, "" for the name alone."""
        tokens = list(re.finditer(r"\S+", text))
        words = [_word(token.group()) for token in tokens]
        for start in range(min(self.within, len(tokens))):
            length = self._name_at(words, start)
            if length and self._leads_in([token.group() for token in tokens[:start]]):
                rest = text[tokens[start + length - 1].end() :]
                return re.sub(r"^[\s,!.?:;…\"'”’)-]*", "", rest).strip()
        return None

    def _name_at(self, words: list[str], start: int) -> int:
        """How many words the name takes at ``start``, written one of its ways; 0 when it is not there."""
        for form in self._forms:
            if tuple(words[start : start + len(form)]) == form:
                return len(form)
        word, name = words[start], "".join(_word(w) for w in self.name.split())
        near = difflib.SequenceMatcher(None, word, name).ratio() >= self.similarity
        return 1 if word and near and _ends_alike(word, name) else 0

    def _leads_in(self, before: list[str]) -> bool:
        """Only lead-ins come before the name, back to the start of the line or the end of a sentence."""
        for token in reversed(before):
            if token.rstrip("\"'”’)").endswith(_ENDS):
                return True
            if _word(token) not in self.lead_ins:
                return False
        return True

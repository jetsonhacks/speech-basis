"""Cut text into sentences as it arrives, so each can be said while the next is still being written.

`SentenceBuffer` takes the text's pieces as they stream in and hands back each
sentence once it is complete: ended by ``.``, ``!``, ``?`` or ``…`` (with any
closing quotes or brackets) and then whitespace, or by a line break. Waiting for
the whitespace is what tells "3.5" and "e.g." from an ending; a period after a
common abbreviation, an initial ("J. R.") or a dotted word ("U.S.") does not end
a sentence; one after a number ("87.5%.", "13.0.") or its unit ("24.6 W.",
"850 ms.") does. A piece with no letters or digits is not a sentence on its own:
it is kept and said with the next. `flush` hands back whatever is left when the
text is done.
"""

from __future__ import annotations

import re

_END = re.compile(r"[.!?…]+[\"'”’)\]]*(?=\s)|\n")
_LAST_WORD = re.compile(r"(\S+)$")
_AFTER_NUMBER = re.compile(r"\d[\d.%°]*\s+\S+$")  # "850 ms", not "3, ext"
ABBREVIATIONS = frozenset(
    {"mr", "mrs", "ms", "dr", "prof", "st", "jr", "sr", "vs", "mt", "approx", "apt", "ave", "ext"}
    | {"jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec"}
)


class SentenceBuffer:
    def __init__(self) -> None:
        self._text = ""

    def add(self, piece: str) -> list[str]:
        """The sentences ``piece`` completes, in order; often none."""
        self._text += piece
        sentences = []
        start = 0
        for match in _END.finditer(self._text):
            if match.group() == "." and _abbreviated(self._text[start : match.start()]):
                continue
            sentence = self._text[start : match.end()].strip()
            if any(char.isalnum() for char in sentence):
                sentences.append(sentence)
                start = match.end()
        self._text = self._text[start:]
        return sentences

    def flush(self) -> str:
        """What is left, the text's last sentence; "" when nothing is."""
        rest, self._text = self._text.strip(), ""
        return rest


def _abbreviated(text: str) -> bool:
    """The word just before a lone period is an abbreviation, an initial, or dotted, so it ends nothing.

    A number is not dotted ("87.5%.", "13.0." end a sentence), and a letter after a number is its
    unit, not an initial ("24.6 W." ends one; "J. R." does not)."""
    found = _LAST_WORD.search(text)
    word = found.group(1).lstrip("(\"'“‘") if found else ""
    if word.lower() in ABBREVIATIONS or (len(word) == 1 and word.isalpha()):
        return not _AFTER_NUMBER.search(text)  # "850 ms." is milliseconds, not Ms.
    return "." in word and not any(char.isdigit() for char in word)

"""Filled pauses (“uh”, “um”, “er”) taken out of a line before anything reads it.

They are hesitation sounds, not words: they hold the turn while the speaker plans what comes next, and say
nothing about what the line means. Speech recognition writes them down faithfully, so every line an
application gets would carry them. Taken out here, once, where the line is heard, everything after reads the
same clean line, and no application needs its own list of them. The line as heard is kept beside it.

Backchannels are not filled pauses: “uh-huh”, “mm-hmm”, “uh-uh” mean yes or no, and stay, as do the
unhyphenated “uh huh” and “mm hmm”. Discourse markers (“okay”, “so”, “well”) carry meaning and stay.
This is English; another language has its own hesitation sounds.
"""

FILLED_PAUSES = frozenset({"uh", "uhh", "uhm", "um", "umm", "er", "erm", "ah", "hmm", "hm", "mm", "mmm"})
BACKCHANNELS = frozenset({("uh", "huh"), ("mm", "hmm")})

_ENDS = ".?!"
_MARKS = ".,;:!?…\"'“”‘’()"


def _core(token: str) -> str:
    return token.strip(_MARKS).casefold()


def without_filled_pauses(text: str) -> str:
    """``text`` with its filled pauses removed; "" when nothing else was said.

    Spacing and punctuation stay as they were, but for the pause's own: “Okay, uh, stop.” → “Okay, stop.”,
    “Mm. Okay.” → “Okay.”. A sentence end said after a final pause moves to the word before it (“Story
    five, um.” → “Story five.”). A line that began with a capital letter still does.
    """
    tokens = text.split()
    kept: list[str] = []
    for index, token in enumerate(tokens):
        core = _core(token)
        pair = (_core(tokens[index - 1]), core) if index else None
        following = (core, _core(tokens[index + 1])) if index + 1 < len(tokens) else None
        if core not in FILLED_PAUSES or pair in BACKCHANNELS or following in BACKCHANNELS:
            kept.append(token)
            continue
        end = token[-1] if token[-1:] in _ENDS and not token.endswith("...") else ""
        if end and index == len(tokens) - 1 and kept:
            kept[-1] = kept[-1].rstrip(",;:…") + ("" if kept[-1][-1:] in _ENDS else end)
    if not any(any(ch.isalnum() for ch in token) for token in kept):
        return ""
    line = " ".join(kept)
    if text[:1].isupper() and line[:1].islower():
        line = line[0].upper() + line[1:]
    return line

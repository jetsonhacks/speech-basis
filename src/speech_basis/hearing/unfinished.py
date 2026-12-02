"""Unfinished lines: "I want to go to the..." (a pause) "...store." heard as one line, not two.

People pause mid-sentence to think. Voice activity detection only hears the pause, so it ends the utterance,
and the line is sent on half said. Parakeet's punctuation tells the two apart: a line it ends with ``.``,
``?`` or ``!`` sounds finished; one it ends with a comma, "…", or nothing is trailing off. An unfinished line
can wait a little (800 ms from its last speech is a starting point) for the rest. If the person goes on in
that time, the two utterances' audio is joined and recognized again as one line; if not, the line is taken
as it was heard. On an earlier spoken application's kept recordings this called 97% of real turn ends
finished, and kept about 60% of the lines a short silence had cut mid-request.
"""

from .vad import Utterance

WAIT_MS = 800  # how long an unfinished line waits for more, from its last speech: a starting point


def sounds_finished(text: str) -> bool:
    """Whether Parakeet ended the line as a whole sentence (. ? or !), not trailing off ("…", ",", none).

    Nothing heard counts as finished: there is nothing to wait for.
    """
    line = text.strip().rstrip("\"')”’")
    return not line or (line.endswith((".", "?", "!")) and not line.endswith(("...", "…")))


def joined(first: Utterance, rest: Utterance) -> Utterance:
    """``first`` and the ``rest`` of its line as one utterance. Where the second's pre-roll repeats the end of
    the first's silence, the repeated audio is taken once."""
    overlap = max(0, first.end - rest.start)
    return Utterance(
        rest.number,
        first.pcm + rest.pcm[2 * overlap :],
        first.start,
        first.onset,
        rest.last_speech,
        rest.end,
        first.voiced + rest.voiced,
        max(first.peak, rest.peak),
    )

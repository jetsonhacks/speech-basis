"""Barge-in: a person talking over the application while it speaks, and the application stopping to listen.

While the application speaks, hearing is held: ordinary speech does not start an utterance, because what the
microphone hears then is mostly the application's own voice (less its echo, with echo cancellation). A
stricter detector listens instead, in two stages. A likely window (after a short cooldown from when speaking
began) is a candidate: the application lowers its voice ("ducks"), in case someone is speaking. Speech that
goes on (160 ms of it) confirms the candidate: the application stops, and what the person said, from just
before their first word, becomes the next utterance. A candidate that falls quiet first (a cough, a knock, a
word of the application's own that got through) lapses, and its audio is let go.

An application can also only watch (`OBSERVE`): the same detector runs, and every stage is reported, but
nothing is lowered or stopped, and what was said over the application is let go, as with no barge-in (`OFF`).
It says what acting (`ACT`) would have done, so a room's barge-in can be judged before it is turned on.

These are starting values, measured in an earlier spoken application on its own hardware; a room may need
others.
"""

from dataclasses import dataclass

from ..audio import HEARING_RATE as SAMPLE_RATE

CANDIDATE, CONFIRMED, LAPSED, KEPT = "candidate", "confirmed", "lapsed", "kept"  # an interruption's stages
OFF, OBSERVE, ACT = "off", "observe", "act"  # barge-in: none; detected and reported only; acted on
MODES = (OFF, OBSERVE, ACT)


@dataclass(frozen=True)
class BargeIn:
    """When talking over the application counts: how likely, for how long, and how soon after it starts."""

    threshold: float = 0.6  # a window this likely begins a candidate
    hold: float = 0.45  # and windows this likely keep it going
    windows: int = 1  # consecutive windows at or above `threshold` that begin a candidate
    confirm_threshold: float = 0.6  # windows this likely count toward confirming it
    confirm_ms: int = 160  # that much speech within a candidate confirms it
    recover_ms: int = 64  # below `hold` this long, a candidate lapses
    cooldown_ms: int = 300  # from when speaking began: nothing before this is a candidate
    duck_gain: float = 0.25  # the application's level while a candidate lasts


@dataclass(frozen=True)
class Interruption:
    """While held, someone may be talking over the application.

    CANDIDATE: speech is likely; CONFIRMED: it went on, and is utterance ``utterance`` under way;
    LAPSED: it fell quiet first, and nothing of it is kept; KEPT: released while a candidate, it is the
    utterance under way. ``sample`` is where it began, and ``decided`` the end of the window that brought
    the stage about (where it lapsed, for LAPSED), in stream samples.
    """

    stage: str
    sample: int
    utterance: int
    decided: int


class BargeInDetector:
    """Interruptions while the application speaks, in two stages: a candidate, then its confirmation or lapse.

    A run of `windows` windows at or above `threshold`, after the cooldown from the hold, is a candidate,
    beginning where its run began. It goes on while windows are at or above `hold`; once windows at or above
    `confirm_threshold` within it add up to `confirm_ms`, it is confirmed; below `hold` for `recover_ms`
    first, it lapses. Positions are stream samples, as the segmenter's.
    """

    def __init__(self, config: BargeIn, window: int | None = None) -> None:
        """``window`` is how many samples each probability is for: by default Silero's (`vad.WINDOW`)."""
        if window is None:
            from .vad import WINDOW as window  # here, not above: vad imports this module
        self._c, self._window = config, window
        ms = SAMPLE_RATE // 1000
        self._cooldown, self._confirm, self._recover = (
            config.cooldown_ms * ms,
            config.confirm_ms * ms,
            config.recover_ms * ms,
        )
        self.begin(0)

    def begin(self, sample: int) -> None:
        """The hold begins at ``sample``."""
        self._since, self._run = sample, 0
        self.candidate = self.confirmed = False
        self.start = self.voiced = self._quiet = 0
        self.peak = 0.0

    def window(self, end: int, probability: float) -> list[str]:
        """The stages the window ending at ``end`` brings about, in order: CANDIDATE, CONFIRMED, LAPSED."""
        c = self._c
        if not self.candidate:
            if end - self._since < self._cooldown or probability < c.threshold:
                self._run, self.voiced = 0, 0
                return []
            self._run += 1
            self.peak = probability if self._run == 1 else max(self.peak, probability)
            if probability >= c.confirm_threshold:
                self.voiced += self._window
            if self._run < c.windows:
                return []
            self.candidate, self.start, self._quiet = True, end - self._run * self._window, 0
            return [CANDIDATE, CONFIRMED] if self.voiced >= self._confirm else [CANDIDATE]
        self.peak = max(self.peak, probability)
        self._quiet = 0 if probability >= c.hold else self._quiet + self._window
        if probability >= c.confirm_threshold:
            self.voiced += self._window
            if self.voiced >= self._confirm and not self.confirmed:
                return [CONFIRMED]
        if self._quiet >= self._recover:
            self.candidate, self.confirmed, self._run, self.voiced = False, False, 0, 0
            return [LAPSED]
        return []

    def carry(self, start: int, peak: float) -> None:
        """The hold began while someone was speaking: what they began at ``start`` is a candidate at once.

        It is not confirmed by what was said before the hold: speech after it must add up to `confirm_ms`, as
        for any candidate, or it lapses (`recover_ms` below `hold`) and is let go as before.
        """
        self.candidate, self.confirmed, self.start, self.peak = True, False, start, peak
        self.voiced = self._quiet = 0
        self._run = self._c.windows

    def observed(self) -> None:
        """Only watching: a confirmed candidate is not taken over. It goes on, not confirmed again, until it
        falls quiet (`recover_ms` below `hold`) and lapses."""
        self.confirmed = True

    def drop(self) -> None:
        """Forget a candidate: it was confirmed, or kept, and is an utterance now."""
        self.candidate, self.confirmed, self._run, self.voiced = False, False, 0, 0

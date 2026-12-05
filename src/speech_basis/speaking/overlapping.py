"""Talking over speaking: what speaking does while someone does, by its barge-in mode and its caller's hook.

With ``barge_in=ACT``, a candidate interruption lowers the voice, a lapse brings it back up, and a confirmed
one stops speaking; with ``OBSERVE``, nothing changes. Either way each stage is kept as an `Overlap`.

What counts as being talked over can be the application's instead: with ``on_overlap``, a confirmed
interruption no longer stops speaking by itself. The voice is lowered as ever, and the hook is called with
each partial of what is said over it (`hearing.partials.Partial`, which needs ``partial_every_ms``) and with
its whole line when it ends (`hearing.hearing.Heard`). It answers `STOP` (speaking stops, and the line is the
next one heard), `CARRY_ON` (full voice again, and what was said is let go: it is never a line) or `DUCK`
(stay lowered, and wait for more). It may answer at once or later (a coroutine): speaking goes on meanwhile.
At the whole line, `DUCK` waits for nothing more: the voice stays lowered, and the line is the next one
heard. Speech Basis ships no rule for what is a "yes" said in passing and what is a "stop".
"""

import asyncio
import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..hearing.barge_in import ACT, CANDIDATE, CONFIRMED, LAPSED, OBSERVE, Interruption
from .speaker import Speaker

if TYPE_CHECKING:  # hearing is a type here only: speaking never makes one
    from ..hearing.hearing import Hearing

STOP, CARRY_ON, DUCK = "stop", "carry on", "duck"  # an overlap hook's answers
ANSWERS = (STOP, CARRY_ON, DUCK)

OverlapHook = Callable[[Any], "str | Awaitable[str]"]  # a `Partial` or a `Heard`, to an answer


@dataclass(frozen=True)
class Overlap:
    """A stage of someone talking over speaking (`barge_in`): CANDIDATE, CONFIRMED, LAPSED or KEPT, when what
    brought it about began and when it was decided (seconds on the monotonic clock, as near as hearing can
    tell), the utterance it is or would be, and whether speaking acted on it (``barge_in=ACT``)."""

    stage: str
    began_at: float
    decided_at: float
    utterance: int
    acted: bool


class Listening:
    """While `Speaking.say` speaks with barge-in: hearing held, and what is heard over it turned into what the
    speaker does. ``interrupted`` is set when speaking is to stop; ``failure`` says if the hook failed."""

    def __init__(
        self,
        hearing: "Hearing",
        speaker: Speaker,
        mode: str,
        overlaps: list[Overlap],
        on_overlap: OverlapHook | None,
        clock: Callable[[], float],
    ) -> None:
        if hearing.barge_in is None:
            raise ValueError("barge-in needs a VAD profile with barge_in (SileroProfile's default).")
        self.hearing, self.speaker, self.mode, self._clock = hearing, speaker, mode, clock
        self.overlaps, self.on_overlap, self.duck = overlaps, on_overlap, hearing.barge_in.duck_gain
        self.interrupted = asyncio.Event()
        self.failure: Exception | None = None
        self._answering: set[asyncio.Task] = set()
        self._done = False

    async def start(self) -> None:
        self.hearing.on_interruption = self.interruption
        if self.on_overlap is not None:
            self.hearing.on_overlap = self.overlap
        await self.hearing.hold(observe=self.mode == OBSERVE)

    async def stop(self) -> None:
        """Speaking has ended: hear as ever. A candidate under way is kept, and seen as KEPT."""
        try:
            await self.hearing.release()
        finally:
            self._done = True
            self.hearing.on_interruption = None
            if self.on_overlap is not None:
                self.hearing.on_overlap = None
            for task in self._answering:
                task.cancel()

    def interruption(self, event: Interruption) -> None:
        """Someone may be talking over it: lower its voice; they are: stop, unless the hook decides; they
        were not: speak up again. Only watching, nothing changes. Either way, the stage is kept."""
        at = getattr(self.hearing, "at", None)
        began, decided = (at(event.sample), at(event.decided)) if at is not None else (self._clock(),) * 2
        self.overlaps.append(Overlap(event.stage, began, decided, event.utterance, self.mode == ACT))
        if self.mode != ACT:
            return
        if event.stage == CANDIDATE:
            self.speaker.gain = self.duck
        elif event.stage == LAPSED:
            self.speaker.gain = 1.0
        elif event.stage == CONFIRMED and self.on_overlap is None:
            self.interrupted.set()

    def overlap(self, said: Any, utterance: int) -> None:
        """A partial or the whole line of what was said over speaking: the hook's answer, acted on."""
        assert self.on_overlap is not None
        try:
            answer = self.on_overlap(said)
            if inspect.isawaitable(answer):
                task = asyncio.get_running_loop().create_task(self._later(answer, utterance))
                self._answering.add(task)
                task.add_done_callback(self._answering.discard)
            else:
                self._answer(answer, utterance)
        except Exception as error:  # noqa: BLE001 - raised by say, once speaking has stopped
            self._fail(error)

    async def _later(self, answer: Awaitable[str], utterance: int) -> None:
        try:
            answered = await answer
            if not self._done:
                self._answer(answered, utterance)
        except Exception as error:  # noqa: BLE001 - raised by say, once speaking has stopped
            self._fail(error)

    def _answer(self, answer: str, utterance: int) -> None:
        if answer == STOP:
            self.interrupted.set()
        elif answer == CARRY_ON:
            self.speaker.gain = 1.0
            self.hearing.let_go(utterance)
        elif answer == DUCK:
            self.speaker.gain = self.duck
        else:
            raise ValueError(f"on_overlap answers one of {', '.join(ANSWERS)}, not {answer!r}.")

    def _fail(self, error: Exception) -> None:
        if self.failure is None:
            self.failure = error
        self.interrupted.set()

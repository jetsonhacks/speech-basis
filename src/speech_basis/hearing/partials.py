"""Partial transcripts: the utterance so far, recognized while it is spoken.

With ``SileroProfile(partial_every_ms=...)``, the segmenter cuts the utterance so far that often while speech
goes on (`vad.PartialCut`), and `Hearing` hands each cut to Parakeet here: one at a time, a cut that comes
while another is out skipped, and a result whose utterance has ended by the time it comes back let go. A
partial decides nothing: the whole utterance is recognized afresh, as ever, and only it is a line.

Each partial is handed to hearing's ``on_partial`` as a `Partial`: Parakeet's text, the text with its filled
pauses removed, the utterance it is part of and how much of it was heard. While an unfinished line waits for
the rest of it, the partial also says the two joined, which is what the line will be if it ends so. Speech
captured over the application while it speaks with barge-in has partials too, each marked ``over_speaking``.

Every 400 ms of speech is about one recognition in three, by Parakeet's 60-80 ms on a Jetson AGX Thor.
"""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass

from .asr import ParakeetASR
from .fillers import without_filled_pauses
from .microphone import SAMPLE_RATE
from .vad import PartialCut


@dataclass(frozen=True)
class Partial:
    """The utterance so far: ``raw`` as Parakeet wrote it, ``text`` with its filled pauses removed."""

    raw: str
    text: str
    utterance: int  # the number of the utterance it is part of
    seconds: float  # of the utterance heard so far, pre-roll included
    joined: str | None = None  # with an unfinished line waiting for its rest: the two, filled pauses removed
    over_speaking: bool = False  # said while the application spoke with barge-in


class Partials:
    """Recognizes the cuts given to `cut`, one at a time, and hands each partial still current to ``deliver``.

    ``under_way`` says which utterance is being heard now (`SileroSegmenter.under_way`); ``waiting`` says the
    unfinished line that waits for its rest, if one does.
    """

    def __init__(
        self,
        asr: ParakeetASR,
        under_way: Callable[[], int | None],
        waiting: Callable[[], str | None],
        deliver: Callable[[Partial], None],
    ) -> None:
        self._asr, self._under_way, self._waiting, self._deliver = asr, under_way, waiting, deliver
        self._out: asyncio.Task | None = None

    def cut(self, cut: PartialCut, over_speaking: bool) -> None:
        """Recognize ``cut``, unless a partial is already out: then it is skipped."""
        if self._out is None or self._out.done():
            self._out = asyncio.get_running_loop().create_task(self._recognize(cut, over_speaking))

    async def _recognize(self, cut: PartialCut, over_speaking: bool) -> None:
        try:
            transcript = await self._asr.transcribe(cut.pcm)
        except Exception:  # noqa: BLE001 - the whole line is recognized afresh, and says if it fails
            return  # a partial decides nothing
        if self._under_way() != cut.number or not transcript.text.strip():
            return  # the utterance has ended (its line is what counts now), or nothing was heard yet
        text = without_filled_pauses(transcript.text)
        waiting = self._waiting()
        joined = without_filled_pauses(f"{waiting} {transcript.text}") if waiting is not None else None
        seconds = len(cut.pcm) / 2 / SAMPLE_RATE
        self._deliver(Partial(transcript.text, text, cut.number, seconds, joined, over_speaking))

    async def close(self) -> None:
        """Stop recognizing: a partial out is let go."""
        if self._out is not None:
            self._out.cancel()
            await asyncio.gather(self._out, return_exceptions=True)
            self._out = None

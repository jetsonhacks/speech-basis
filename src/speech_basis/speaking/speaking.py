"""Speaking: text, as it arrives, cut into sentences, normalized, synthesized and played, all at once.

Four steps turn text into sound, and each overlaps the next, so the first sentence is heard while the rest
of the text is still being written:

    text pieces -> sentences (SentenceBuffer) -> normalized (normalize) -> speech (Phonon) -> speaker

The sentence is the unit. It is the first thing that can be spoken on its own, the normalizer needs a whole
one for context ("4" + "2°C" is one number), and Phonon makes one at a time. Phonon starts on the next
sentence as soon as the one before it is made, not when it has been heard, so it stays ahead of the speaker.

`say` returns a `Spoken`: each sentence as it was given and as it was sent to be spoken, with how long it
took. The text an application gave is never changed; only what Phonon reads is.

With ``say(text, barge_in=ACT)``, a person can talk over it. Speaking holds hearing (see `hearing.barge_in`):
while someone may be talking, it lowers its voice; once they clearly are, it stops at once, and `Spoken`
says it was interrupted and how much of each sentence had been heard, so the application knows what the
person heard. What they said is hearing's next line, from just before their first word. With
``barge_in=OBSERVE`` the same is detected and changes nothing: no lower voice, no stop, and what was said over
it is let go. Either way `Spoken.overlaps` lists each stage seen, with its times, to judge barge-in by.
"""

import asyncio
import time
from collections.abc import AsyncIterable, AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ..hearing.barge_in import ACT, CANDIDATE, CONFIRMED, LAPSED, MODES, OBSERVE, OFF, Interruption
from .sentences import SentenceBuffer
from .speaker import BYTES_PER_SECOND, Speaker
from .tts import PhononTTS

if TYPE_CHECKING:  # hearing is a type here only: speaking never makes one
    from ..hearing.hearing import Hearing

MAX_QUEUED_SECONDS = 120  # how far synthesis may run ahead of the speaker, at most
PIECES_PER_SECOND = 1 / 0.08  # Phonon's frames are 80 ms
MAX_QUEUED_SENTENCES = 16  # cut but not yet synthesized: past this, the text's source waits


@dataclass
class Sentence:
    """One sentence: ``text`` as given, ``said`` as sent to be spoken, the ``seconds`` of its audio that
    reached the speaker, and how many of those were heard before speaking ended (all, unless it was
    interrupted). A sentence never reached, because speaking was interrupted first, has none of either."""

    text: str
    said: str
    seconds: float = 0.0
    heard_seconds: float = 0.0
    starts_at: float | None = None  # where its audio began on the speaker, in seconds of audio written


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


@dataclass
class Spoken:
    """What `say` said, and when. Times are seconds on the monotonic clock."""

    sentences: list[Sentence] = field(default_factory=list)
    started_at: float = 0.0  # say was called
    first_sentence_at: float | None = None  # the first whole sentence was ready
    first_sound_at: float | None = None  # its first audio went to the speaker
    finished_at: float | None = None  # the last audio had played
    underruns: int = 0  # gaps where the speaker ran out of audio
    interrupted: bool = False  # someone talked over it, and it stopped
    overlaps: list[Overlap] = field(default_factory=list)  # each stage of talking over it, with barge-in

    @property
    def text(self) -> str:
        """All of the text, as given."""
        return " ".join(sentence.text for sentence in self.sentences)

    @property
    def heard_text(self) -> str:
        """The sentences the person heard, at least in part: what a conversation's history should keep."""
        return " ".join(sentence.text for sentence in self.sentences if sentence.heard_seconds > 0)

    @property
    def first_sound_seconds(self) -> float | None:
        """From the first whole sentence to its first sound: what speaking adds before anything is heard."""
        if self.first_sentence_at is None or self.first_sound_at is None:
            return None
        return self.first_sound_at - self.first_sentence_at


_ENGLISH = object()  # normalize's default: the English pipeline, if the `english` extra is installed


class Speaking:
    """Speaks text on ``speaker`` with ``tts``, normalizing each sentence first.

    ``normalize`` is a function from a sentence to the text sent for synthesis: by default the English
    pipeline for Phonon (`normalize.phonon`, which needs the `english` extra), or None to send text as
    written.
    ``hearing`` is what to listen with for barge-in. Use it as an async context manager: it opens the speaker
    and the TTS connection, and closes both.
    """

    def __init__(
        self,
        speaker: Speaker,
        tts: PhononTTS,
        normalize: Callable[[str], str] | None = _ENGLISH,  # type: ignore[assignment]
        hearing: "Hearing | None" = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.speaker, self.tts, self.hearing, self._clock = speaker, tts, hearing, clock
        if normalize is _ENGLISH:
            try:
                from .normalize import phonon
            except ImportError as error:
                raise ImportError(
                    "English normalization needs the english extra: install speech-basis[english], "
                    "or pass normalize=None to speak text as written."
                ) from error
            normalize = phonon()
        self.normalize = normalize

    async def __aenter__(self) -> "Speaking":
        await self.tts.__aenter__()
        try:
            await self.speaker.open()
        except BaseException:
            await self.tts.__aexit__(None, None, None)
            raise
        return self

    async def __aexit__(self, *_) -> None:
        try:
            await self.speaker.close()
        finally:
            await self.tts.__aexit__(None, None, None)

    async def say(
        self,
        text: str | AsyncIterable[str],
        on_sentence: Callable[[Sentence], None] | None = None,
        barge_in: str | bool = OFF,
    ) -> Spoken:
        """Speak ``text``, a string or an async iterator of pieces of it, and return what was said.

        ``on_sentence`` is called with each sentence as its first sound goes to the speaker: to show it as
        a caption, say. ``barge_in`` is `OFF`, `OBSERVE` or `ACT` (True is `ACT`): with `ACT`, someone talking
        over it stops it; with `OBSERVE` that is only reported (see the module's text). Returns once the last
        sound has played, or once it was interrupted. If synthesis or the speaker fails, or the caller
        cancels, the speaker is silenced at once and the error (or cancellation) is raised.
        """
        mode = ACT if barge_in is True else OFF if barge_in is False else barge_in
        if mode not in MODES:
            raise ValueError(f"barge_in is one of {', '.join(MODES)}, not {barge_in!r}.")
        listening = self._listener() if mode != OFF else None
        spoken = Spoken(started_at=self._clock())
        underruns = self.speaker.underruns
        sentences: asyncio.Queue[Sentence | None] = asyncio.Queue(maxsize=MAX_QUEUED_SENTENCES)
        audio: asyncio.Queue[tuple[Sentence, bytes] | None] = asyncio.Queue(
            maxsize=round(MAX_QUEUED_SECONDS * PIECES_PER_SECOND)
        )
        interrupted = asyncio.Event()
        if listening is not None:
            hearing, duck = listening
            hearing.on_interruption = lambda event: self._interruption(event, spoken, mode, interrupted, duck)
            await hearing.hold(observe=mode == OBSERVE)
        tasks = [
            asyncio.create_task(self._cut(text, spoken, sentences)),
            asyncio.create_task(self._synthesize(sentences, audio)),
            asyncio.create_task(self._play(audio, spoken, on_sentence)),
        ]
        try:
            if await self._until_done_or(interrupted, tasks):
                spoken.interrupted = True
                played = self.speaker.played_seconds
                await self._silence(tasks)
                _heard(spoken, played)
                return spoken
        except BaseException:
            await self._silence(tasks)
            raise
        finally:
            spoken.underruns = self.speaker.underruns - underruns
            self.speaker.gain = 1.0
            if listening is not None:
                try:
                    await listening[0].release()  # a candidate under way is kept, and seen as KEPT
                finally:
                    listening[0].on_interruption = None
        for sentence in spoken.sentences:
            sentence.heard_seconds = sentence.seconds
        return spoken

    def _listener(self) -> "tuple[Hearing, float]":
        """What barge-in listens with, and how far speaking ducks while someone may be talking over it."""
        if self.hearing is None:
            raise ValueError("barge-in needs something to listen with: Speaking(..., hearing=hearing).")
        if self.hearing.barge_in is None:
            raise ValueError("barge-in needs a VAD profile with barge_in (SileroProfile's default).")
        return self.hearing, self.hearing.barge_in.duck_gain

    def _interruption(
        self, event: Interruption, spoken: Spoken, mode: str, interrupted: asyncio.Event, duck: float
    ) -> None:
        """Someone may be talking over it: lower its voice; they are: stop; they were not: speak up again.
        Only watching, nothing changes. Either way, the stage is kept in ``spoken``."""
        at = getattr(self.hearing, "at", None)
        began, decided = (at(event.sample), at(event.decided)) if at is not None else (self._clock(),) * 2
        spoken.overlaps.append(Overlap(event.stage, began, decided, event.utterance, mode == ACT))
        if mode != ACT:
            return
        if event.stage == CANDIDATE:
            self.speaker.gain = duck
        elif event.stage == LAPSED:
            self.speaker.gain = 1.0
        elif event.stage == CONFIRMED:
            interrupted.set()

    @staticmethod
    async def _until_done_or(interrupted: asyncio.Event, tasks: list[asyncio.Task]) -> bool:
        """Wait for all of ``tasks``, raising the first failure; True if ``interrupted`` came first."""
        everything = asyncio.gather(*tasks)
        # Collected however it ends, so an interruption or the caller's cancel leaves no "never retrieved".
        everything.add_done_callback(lambda done: done.cancelled() or done.exception())
        stopped = asyncio.create_task(interrupted.wait())
        try:
            await asyncio.wait({everything, stopped}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            stopped.cancel()
        if everything.done():
            everything.result()  # raises the first failure, if there was one
            return False
        return True

    async def _silence(self, tasks: list[asyncio.Task]) -> None:
        """Stop the speaker first, then wait for the steps to clean up: a slow cleanup (asking Phonon to stop
        making the rest, closing the text's stream) must not keep the old text playing."""
        for task in tasks:
            task.cancel()
        await self.speaker.stop()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _cut(self, text: str | AsyncIterable[str], spoken: Spoken, sentences: asyncio.Queue) -> None:
        """Text, as it arrives, into whole sentences, each normalized and queued for synthesis."""
        buffer = SentenceBuffer()
        async for piece in _pieces(text):
            for sentence in buffer.add(piece):
                await sentences.put(self._sentence(sentence, spoken))
        if rest := buffer.flush():
            await sentences.put(self._sentence(rest, spoken))
        await sentences.put(None)

    def _sentence(self, text: str, spoken: Spoken) -> Sentence:
        if spoken.first_sentence_at is None:
            spoken.first_sentence_at = self._clock()
        sentence = Sentence(text, self._said(text))
        spoken.sentences.append(sentence)
        return sentence

    def _said(self, text: str) -> str:
        """What Phonon is sent for ``text``: normalized, or as written if normalization fails."""
        if self.normalize is None:
            return text
        try:
            return self.normalize(text)
        except Exception:  # noqa: BLE001 - a sentence said as written beats one not said
            return text

    async def _synthesize(self, sentences: asyncio.Queue, audio: asyncio.Queue) -> None:
        """One sentence at a time, in order, each as soon as the one before it is made."""
        while (sentence := await sentences.get()) is not None:
            async for pcm in self.tts.stream(sentence.said):
                await audio.put((sentence, pcm))
        await audio.put(None)

    async def _play(self, audio: asyncio.Queue, spoken: Spoken, on_sentence) -> None:
        """Each piece of audio to the speaker as it comes; then wait until the last of it has played."""
        playing = None
        while (item := await audio.get()) is not None:
            sentence, pcm = item
            if spoken.first_sound_at is None:
                spoken.first_sound_at = self._clock()
            if sentence is not playing:
                playing, sentence.starts_at = sentence, self.speaker.written_seconds
                if on_sentence is not None:
                    on_sentence(sentence)
            await self.speaker.write(pcm)
            sentence.seconds += len(pcm) / BYTES_PER_SECOND
        await self.speaker.finish()
        spoken.finished_at = self._clock()


def _heard(spoken: Spoken, played: float) -> None:
    """How much of each sentence had played when speaking stopped, ``played`` seconds into its audio."""
    for sentence in spoken.sentences:
        if sentence.starts_at is not None:
            sentence.heard_seconds = min(sentence.seconds, max(0.0, played - sentence.starts_at))


async def _pieces(text: str | AsyncIterable[str]) -> AsyncIterator[str]:
    if isinstance(text, str):
        yield text
    else:
        async for piece in text:
            yield piece

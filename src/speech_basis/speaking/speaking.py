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
person heard, and when the speaker was silenced and the room estimated to have gone quiet (`stopped_at`,
`quiet_at`). What they said is hearing's next line, from just before their first word. With
``barge_in=OBSERVE`` the same is detected and changes nothing: no lower voice, no stop, and what was said over
it is let go. Either way `Spoken.overlaps` lists each stage seen, with its times, to judge barge-in by. With
``on_overlap``, the words said over it decide whether it stops (see `overlapping`).

Each `say` returns once what it said has been heard, so a second `say` starts after the first's last sound
and the second's first synthesis: a gap. Lines meant to run on, one after another, are said inside
``async with speaking.stretch():``, where a `say` returns once its audio is written, and the next follows it
on the speaker with no gap. Leaving the stretch waits until all of it has been heard, however it is left.

An application's own sounds go into the same stream. `sound` plays one after what has been said and before
what follows (a chime before an announcement, or silence for a pause between lines): it returns once the
sound has begun, so the next line is made while it plays, and that line is written after it, not over it.
`sound_in_gap` plays one only into a gap: while `say` waits for the application's text (a reply still being
worked out) and everything written has been heard. It is refused while words are made, written or still to
be heard. Both return as the sound begins, and what comes while it plays follows it.

The application can stop it the same way, with `interrupt`: for a barge-in of its own, or a Stop button.
`say` then returns as it does when someone talks over it, interrupted, with how much of each sentence was
heard. Cancelling the task that awaits `say` stops it too, but raises, and what was heard is lost.
"""

import asyncio
import time
from collections.abc import AsyncIterable, AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ..hearing.barge_in import ACT, MODES, OFF
from .overlapping import Listening, Overlap, OverlapHook
from .sentences import SentenceBuffer
from .speaker import BYTES_PER_SECOND, Speaker
from .tts import TTS

if TYPE_CHECKING:  # hearing is a type here only: speaking never makes one
    from ..hearing.hearing import Hearing

MAX_QUEUED_SECONDS = 120  # how far synthesis may run ahead of the speaker, at most
PIECES_PER_SECOND = 1 / 0.08  # Phonon's frames are 80 ms
MAX_QUEUED_SENTENCES = 16  # cut but not yet synthesized: past this, the text's source waits
SOUND_BEGINS_SECONDS = 0.1  # how much of a sound `sound` writes before it returns, the rest as it plays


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


@dataclass
class Spoken:
    """What `say` said, and when. Times are seconds on the monotonic clock."""

    sentences: list[Sentence] = field(default_factory=list)
    started_at: float = 0.0  # say was called
    first_sentence_at: float | None = None  # the first whole sentence was ready
    first_sound_at: float | None = None  # its first audio went to the speaker
    finished_at: float | None = None  # the last audio had played (in a stretch: was written)
    underruns: int = 0  # gaps where the speaker ran out of audio
    interrupted: bool = False  # it stopped before the end: someone talked over it, or `interrupt` was called
    stopped_at: float | None = None  # interrupted: when the speaker's `stop` returned
    quiet_at: float | None = None  # interrupted: when the room went quiet, estimated (`quiet_after_stop`)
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

    ``speaker`` is any `Speaker`: PipeWire's (`PipeWireSpeaker`, `default_speaker`), or an output of the
    application's own; what was heard on an interruption is what it says was heard.
    ``tts`` is any `TTS`: Phonon's (`PhononTTS`), or one of the application's own in front of it.
    ``normalize`` is a function from a sentence to the text sent for synthesis: by default the English
    pipeline for Phonon (`normalize.phonon`, which needs the `english` extra), or None to send text as
    written.
    ``hearing`` is what to listen with for barge-in. Use it as an async context manager: it opens the speaker
    and the TTS connection, and closes both.
    """

    def __init__(
        self,
        speaker: Speaker,
        tts: TTS,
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
        self._interrupting: asyncio.Event | None = None  # the `say` under way's, for `interrupt`
        self._stretches = 0  # stretches entered, not yet left: while any is, `say` does not wait to be heard
        self._writing = asyncio.Lock()  # one writer at a time: words, or a sound
        self._sounding: asyncio.Task | None = None  # the rest of a sound, being written as it plays
        self._saying: _Saying | None = None  # the `say` under way's steps, for `sound_in_gap`

    def interrupt(self) -> bool:
        """Stop what `say` is saying now, as someone talking over it would: the speaker is silenced, and `say`
        returns what was said, interrupted, with how much of each sentence was heard. False, changing nothing,
        when nothing is being said. Call it on the event loop that `say` runs on."""
        if self._interrupting is None or self._interrupting.is_set():
            return False
        self._interrupting.set()
        return True

    @asynccontextmanager
    async def stretch(self) -> AsyncIterator["Speaking"]:
        """Say several lines as one stretch of sound: inside it, each `say` returns once its audio has been
        written, not heard, so the next follows with no gap. Leaving it waits until everything written has
        been heard, also when the body raises or is cancelled. An interruption ends only the `say` under way;
        whether to say the rest is the application's to decide. Stretches may nest: the outermost waits."""
        self._stretches += 1
        try:
            yield self
        finally:
            self._stretches -= 1
            if not self._stretches:
                await self._sounded()
                await self.speaker.finish()

    async def sound(self, pcm: bytes) -> None:
        """Play ``pcm`` (16-bit mono, 24 kHz) after what has been said, between one `say` and the next: a
        chime before the words, or `speaker.silence` for a pause. It returns once the sound has begun, and is
        written as it plays; what follows (a `say`, whose words are made meanwhile, or another sound) is
        written after it. Outside a stretch, the next `say` or leaving `Speaking` waits for it to be heard."""
        await self._sounded()
        begins = round(SOUND_BEGINS_SECONDS * BYTES_PER_SECOND) // 2 * 2
        async with self._writing:
            await self.speaker.write(pcm[:begins])
        if len(pcm) > begins:
            self._sounding = asyncio.create_task(self._write_sound(pcm[begins:]))

    async def sound_in_gap(self, pcm: bytes) -> bool:
        """Play ``pcm`` now, if `say` is waiting for its text and everything written has been heard: a sound
        that fills the wait (a pulse while a reply is worked out). False, playing nothing, otherwise: while
        words are made, written or still to be heard, or when nothing is being said. It returns at once,
        the sound written as it plays: words that come meanwhile follow it, and an interruption silences it
        with them."""
        if self._sounding is not None and self._sounding.done():
            await self._sounded()  # the last sound, written: its failure, if it failed, is raised here
        saying, speaker = self._saying, self.speaker
        writing = self._sounding is not None or self._writing.locked()
        if saying is None or not saying.in_gap or writing or speaker.played_seconds < speaker.written_seconds:
            return False
        self._sounding = asyncio.create_task(self._write_sound(pcm))
        return True

    async def _write_sound(self, pcm: bytes) -> None:
        async with self._writing:
            await self.speaker.write(pcm)

    async def _sounded(self) -> None:
        """Wait until the sound being written, if any, is written; raise its failure. One cancelled (by an
        interruption) is let go; cancelling the wait cancels the sound."""
        sounding = self._sounding
        if sounding is None:
            return
        try:
            await asyncio.wait({sounding})
        except asyncio.CancelledError:
            sounding.cancel()
            raise
        finally:
            if self._sounding is sounding and sounding.done():
                self._sounding = None
        if not sounding.cancelled():
            sounding.result()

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
            await self._sounded()
        finally:
            await self._close()

    async def _close(self) -> None:
        try:
            await self.speaker.close()
        finally:
            await self.tts.__aexit__(None, None, None)

    async def say(
        self,
        text: str | AsyncIterable[str],
        on_sentence: Callable[[Sentence], None] | None = None,
        barge_in: str | bool = OFF,
        on_overlap: OverlapHook | None = None,
        as_written: bool = False,
    ) -> Spoken:
        """Speak ``text``, a string or an async iterator of pieces of it, and return what was said.

        ``on_sentence`` is called with each sentence as its first sound goes to the speaker: to show it as
        a caption, say. ``barge_in`` is `OFF`, `OBSERVE` or `ACT` (True is `ACT`): with `ACT`, someone talking
        over it stops it; with `OBSERVE` that is only reported (see the module's text). With `ACT` and
        ``on_overlap``, what was said over it decides (`overlapping`). Returns once the last sound has
        played, or once it was interrupted: by someone talking over it, or by `interrupt`. If synthesis or
        the speaker fails, or the caller cancels, the speaker is silenced at once and the error (or
        cancellation) is raised.

        With ``as_written``, each sentence is sent to the speech model exactly as written, not normalized:
        text already written to be said (a script's recitation, say), in this call only.
        """
        mode = ACT if barge_in is True else OFF if barge_in is False else barge_in
        if mode not in MODES:
            raise ValueError(f"barge_in is one of {', '.join(MODES)}, not {barge_in!r}.")
        if on_overlap is not None and mode != ACT:
            raise ValueError("on_overlap decides what barge-in does: it needs barge_in=ACT.")
        spoken = Spoken(started_at=self._clock())
        listening = None
        if mode != OFF:
            hearing = self._listener()
            listening = Listening(hearing, self.speaker, mode, spoken.overlaps, on_overlap, self._clock)
        underruns = self.speaker.underruns
        sentences: asyncio.Queue[Sentence | None] = asyncio.Queue(maxsize=MAX_QUEUED_SENTENCES)
        audio: asyncio.Queue[tuple[Sentence, bytes] | None] = asyncio.Queue(
            maxsize=round(MAX_QUEUED_SECONDS * PIECES_PER_SECOND)
        )
        if listening is not None:
            await listening.start()
        self._interrupting, self._saying = asyncio.Event(), _Saying(sentences, audio)
        stops = [self._interrupting] + ([listening.interrupted] if listening is not None else [])
        tasks = [
            asyncio.create_task(self._cut(text, spoken, sentences, as_written)),
            asyncio.create_task(self._synthesize(sentences, audio)),
            asyncio.create_task(self._play(audio, spoken, on_sentence)),
        ]
        failure = None
        try:
            if await self._until_done_or(stops, tasks):
                spoken.interrupted = True
                played = self.speaker.played_seconds
                spoken.stopped_at = await self._silence(tasks)
                spoken.quiet_at = spoken.stopped_at + getattr(self.speaker, "quiet_after_stop", 0.0)
                _heard(spoken, played)
                if listening is None or listening.failure is None:
                    return spoken
                failure = listening.failure  # the overlap hook failed: raised once all is cleaned up
        except BaseException:
            await self._silence(tasks)
            raise
        finally:
            self._interrupting = self._saying = None
            spoken.underruns = self.speaker.underruns - underruns
            self.speaker.gain = 1.0
            if listening is not None:
                await listening.stop()
        if failure is not None:
            raise failure
        for sentence in spoken.sentences:
            sentence.heard_seconds = sentence.seconds
        return spoken

    def _listener(self) -> "Hearing":
        """What barge-in listens with."""
        if self.hearing is None:
            raise ValueError("barge-in needs something to listen with: Speaking(..., hearing=hearing).")
        return self.hearing

    @staticmethod
    async def _until_done_or(stops: list[asyncio.Event], tasks: list[asyncio.Task]) -> bool:
        """Wait for all of ``tasks``, raising the first failure; True if any of ``stops`` came first."""
        everything = asyncio.gather(*tasks)
        # Collected however it ends, so an interruption or the caller's cancel leaves no "never retrieved".
        everything.add_done_callback(lambda done: done.cancelled() or done.exception())
        stopped = {asyncio.create_task(stop.wait()) for stop in stops}
        try:
            await asyncio.wait({everything, *stopped}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for waiting in stopped:
                waiting.cancel()
        if everything.done():
            everything.result()  # raises the first failure, if there was one
            return False
        return True

    async def _silence(self, tasks: list[asyncio.Task]) -> float:
        """Stop the speaker first, then wait for the steps to clean up: a slow cleanup (asking Phonon to stop
        making the rest, closing the text's stream) must not keep the old text playing. Returns when the
        speaker's `stop` returned."""
        sounding, self._sounding = self._sounding, None  # a sound in the gap, silenced with the words
        tasks = tasks + [sounding] if sounding is not None else tasks
        for task in tasks:
            task.cancel()
        await self.speaker.stop()
        stopped_at = self._clock()
        await asyncio.gather(*tasks, return_exceptions=True)
        return stopped_at

    async def _cut(
        self, text: str | AsyncIterable[str], spoken: Spoken, sentences: asyncio.Queue, as_written: bool
    ) -> None:
        """Text, as it arrives, into whole sentences, each normalized (unless ``as_written``) and queued for
        synthesis."""
        buffer, saying = SentenceBuffer(), self._saying
        async for piece in _pieces(text):
            for sentence in buffer.add(piece):
                await sentences.put(self._sentence(sentence, spoken, as_written))
        if saying is not None:
            saying.text_given = True
        if rest := buffer.flush():
            await sentences.put(self._sentence(rest, spoken, as_written))
        await sentences.put(None)

    def _sentence(self, text: str, spoken: Spoken, as_written: bool) -> Sentence:
        if spoken.first_sentence_at is None:
            spoken.first_sentence_at = self._clock()
        sentence = Sentence(text, text if as_written else self._said(text))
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
        saying = self._saying
        while (sentence := await sentences.get()) is not None:
            if saying is not None:
                saying.synthesizing = True
            async for pcm in self.tts.stream(sentence.said):
                await audio.put((sentence, pcm))
            if saying is not None:
                saying.synthesizing = False
        await audio.put(None)

    async def _play(self, audio: asyncio.Queue, spoken: Spoken, on_sentence) -> None:
        """Each piece of audio to the speaker as it comes; then wait until the last of it has played, unless
        in a stretch, whose end waits instead. A sound begun before it (`sound`) is written first."""
        await self._sounded()
        playing = None
        while (item := await audio.get()) is not None:
            sentence, pcm = item
            if spoken.first_sound_at is None:
                spoken.first_sound_at = self._clock()
            if sentence is not playing:
                playing, sentence.starts_at = sentence, self.speaker.written_seconds
                if on_sentence is not None:
                    on_sentence(sentence)
            # Counted as it goes to the speaker, which may take a while to write a long piece: a stop
            # meanwhile finds the sentence begun, and what of it was heard is what the speaker says played.
            sentence.seconds += len(pcm) / BYTES_PER_SECOND
            await self._sounded()  # a sound in the gap, if one is being written, first
            async with self._writing:
                await self.speaker.write(pcm)
        if not self._stretches:
            await self.speaker.finish()
        spoken.finished_at = self._clock()


@dataclass
class _Saying:
    """Where the `say` under way's steps are, for `sound_in_gap`."""

    sentences: asyncio.Queue
    audio: asyncio.Queue
    text_given: bool = False  # all of the application's text has arrived
    synthesizing: bool = False  # a sentence is being made

    @property
    def in_gap(self) -> bool:
        """Waiting for more text, with nothing cut, made or to write."""
        idle = not self.synthesizing and self.sentences.empty() and self.audio.empty()
        return not self.text_given and idle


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

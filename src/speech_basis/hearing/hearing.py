"""Hearing: from a microphone to clean lines of text, one for each thing a person says.

    microphone -> utterances (Silero VAD) -> text (Parakeet) -> filled pauses removed -> a line

The microphone is read all the time, and every piece goes through Silero at once, so an utterance is cut the
moment its end-of-utterance silence has passed, however long the application takes with the line before.
Each utterance is then sent to Parakeet, and its text has its filled pauses ("uh", "um") taken out. A line
that is only hesitation, or that Parakeet heard nothing in, is not a line, and is not handed on.

A line that does not sound finished ("I want to go to the") waits ``wait_for_rest_ms`` (800 ms) from its
last speech for the rest, and the two are heard again as one (see `unfinished`). A finished line never waits;
``wait_for_rest_ms=0`` turns the waiting off.

With a wake word (``wake=WakeWord("Juniper")``, see `wake`), each line says whether it was addressed to the
application and what follows the name. Hearing never drops a line that was not: whether one must be is the
application's to decide. While it must, the application sets ``wake_required``, and a line that was not
addressed is never held for the rest of it, so the next one ("Juniper, ...") begins a line of its own.

``on_speech`` is told when speech begins (True: the segmenter has begun an utterance) and when it ends
(False: the utterance ended, was too short to be one, or was let go by a hold or a reopening), for an
application that does something while someone is talking.

The stream's health is watched (see `health`): a muted microphone is reported, and a stream that stalls or
stops delivering is reopened, once per episode. ``on_health`` hears each change of state, with what was seen.
A stream that ends (`MicrophoneStopped`: the device was unplugged, say) waits to be reopened too; if it
does not come back before the reopenings run out, hearing raises that error. Without the watch, it raises it
at once. A microphone given by its card (`pipewire.Device`) that is not connected, at the start or after its
stream ends, is reported `MISSING` and looked for again every 2 s; hearing goes on with it when it returns,
and never hears by another.

While the application speaks with barge-in, hearing is held (`hold`, `release`): its segmenter hears nothing
as speech but someone talking over it (see `barge_in`), and each stage of that is handed to `on_interruption`,
which speaking sets. A confirmed interruption becomes the next line, from just before its first word.

With ``SileroProfile(partial_every_ms=...)``, the utterance so far is recognized while it is spoken, and each
`Partial` is handed to ``on_partial`` (see `partials`); ``async for`` still gives whole lines only. Over
speaking, partials and the whole line are handed to ``on_overlap`` as well, which speaking sets when its
caller decides what talking over it means (`Speaking.say`'s ``on_overlap``); what it lets go (`let_go`) is
never a line. A line said over speaking that ends while it still speaks holds hearing again.

Waiting for a line can be cut short, by a timeout or a cancellation: nothing is lost, and the next wait goes
on where it stopped. An utterance Parakeet cannot recognize (its server stopped, say) is skipped, and
reported to ``on_recognition_error`` if one is given, so an ``async for`` over hearing goes on; without one,
its `ASRError` is raised, which ends an ``async for``, though the next wait still goes on.
"""

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass

from .. import pipewire
from .asr import ASRError, ParakeetASR, Transcript
from .barge_in import Interruption
from .fillers import without_filled_pauses
from .health import CHECK_SECONDS, MISSING, MISSING_RETRY_SECONDS, OK, MicHealth, source_muted
from .microphone import SAMPLE_RATE, Microphone, MicrophoneStopped
from .partials import Partial, Partials
from .unfinished import WAIT_MS, joined, sounds_finished
from .vad import PartialCut, SileroVAD, Utterance
from .wake import WakeWord

MAX_WAITING = 32  # utterances heard but not yet taken; the oldest is let go past this
_DROPPED, _ENDED = object(), object()  # speech that did not become an utterance; the microphone stopped


@dataclass(frozen=True)
class Heard:
    """One line: ``raw`` as Parakeet wrote it, ``text`` with its filled pauses removed. Times are seconds on
    the monotonic clock."""

    raw: str
    text: str
    utterance: Utterance
    transcript: Transcript
    speech_began_at: float  # Silero first called it speech
    speech_ended_at: float  # its last speech
    heard_at: float  # its text was ready
    joined: bool = False  # an unfinished line, joined with the rest of it
    addressed: bool | None = None  # began with the wake word; None when hearing has none
    prompt: str | None = None  # what followed the wake word ("" for the name alone), when addressed

    @property
    def hearing_seconds(self) -> float:
        """From the end of speech to the line: the time hearing adds (the end silence, then recognition)."""
        return self.heard_at - self.speech_ended_at


class Hearing:
    """Lines heard on ``microphone``: an async context manager, and an async iterator of `Heard`."""

    def __init__(
        self,
        microphone: Microphone,
        vad: SileroVAD,
        asr: ParakeetASR,
        wait_for_rest_ms: int = WAIT_MS,
        on_health: Callable[[str, str], None] | None = None,
        watch_health: bool = True,
        wake: WakeWord | None = None,
        on_recognition_error: Callable[[ASRError], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
        on_partial: Callable[[Partial], None] | None = None,
        on_speech: Callable[[bool], None] | None = None,
    ) -> None:
        self.microphone, self.vad, self.asr, self._clock = microphone, vad, asr, clock
        self._on_recognition_error = on_recognition_error
        self.wait_for_rest_ms = wait_for_rest_ms
        self.wake = wake
        self.wake_required = False  # set by the application while only addressed lines count
        self.segmenter = vad.segmenter()
        self.health = MicHealth(lambda: source_muted(microphone.target), clock)
        self._on_health, self._watch_health = on_health, watch_health
        self._waiting: asyncio.Queue = asyncio.Queue()
        self._tasks: list[asyncio.Task] = []
        self._ready = asyncio.Event()  # the microphone is open: cleared while it is reopened
        self._openings = 0  # how many times the microphone has been reopened
        self._segmenting = asyncio.Lock()  # one feed, hold or release of the segmenter at a time
        self._held = False  # the application is speaking with barge-in
        self.on_interruption: Callable[[Interruption], None] | None = None  # set by speaking, while held
        self._observe = False  # held only to watch (`hold`)
        self.on_partial = on_partial
        self.on_speech = on_speech
        self._speaking = False  # as last told to on_speech
        # Set by speaking, while held, when its caller decides what talking over it means: each partial and
        # line said over it, with its utterance's number.
        self.on_overlap: Callable[[Partial | Heard, int], None] | None = None
        self._partials = Partials(asr, lambda: self.segmenter.under_way, self._waiting_text, self._partial)
        self._early: dict[int, asyncio.Task] = {}  # lines said over speaking, recognized as they end
        self._let_go: set[int] = set()  # utterances never to be lines
        self._read_samples, self._read_at = 0, 0.0
        # Where the lines stand between waits for them, so a cancelled wait loses nothing (see __anext__).
        self._to_recognize: tuple[Utterance, bool] | None = None  # an utterance, and whether it is joined
        self._unfinished: tuple[Utterance, Transcript, bool] | None = None  # waiting for the rest of it
        self._ended = False  # the microphone's stream has ended
        self._stopped: MicrophoneStopped | None = None  # the stream ended by itself: waiting to be reopened
        self._looking = False  # a missing microphone is being looked for: the health watch leaves it be

    async def __aenter__(self) -> "Hearing":
        await self.asr.__aenter__()
        missing = False
        try:
            await self.microphone.open()
        except pipewire.DeviceMissing:
            missing = True  # reported as it is looked for
        except BaseException:
            await self.asr.__aexit__(None, None, None)
            raise
        self._tasks = [asyncio.create_task(self._read())]
        if missing:  # it is looked for again, and read once it is there
            self._tasks.append(asyncio.create_task(self._reopen()))
        else:
            self._ready.set()
        if self._watch_health:
            self._tasks.append(asyncio.create_task(self._watch()))
        return self

    async def __aexit__(self, *_) -> None:
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        await self._partials.close()
        self._forget_early()
        try:
            await self.microphone.close()
        finally:
            await self.asr.__aexit__(None, None, None)

    def at(self, sample: int) -> float:
        """When the stream's ``sample`` was recorded, on the monotonic clock (as near as reads tell)."""
        return self._read_at - (self._read_samples - sample) / SAMPLE_RATE

    async def _read(self) -> None:
        """Every piece of the microphone, through Silero as it arrives; each utterance queued to be
        recognized."""
        try:
            while True:
                await self._ready.wait()
                opening = self._openings
                try:
                    pcm = await self.microphone.read()
                except MicrophoneStopped as stopped:
                    if not self._watch_health:
                        raise
                    self._ready.clear()
                    if getattr(self.microphone, "device", None) is not None:  # by its card: wait for it
                        self._tasks.append(asyncio.create_task(self._reopen()))
                    else:
                        self._stopped = stopped  # the health watch reopens it, or gives up and ends hearing
                    continue
                if not pcm:
                    if self._openings != opening or not self._ready.is_set():
                        continue  # that stream was closed to be opened again: read the new one
                    break
                self.health.feed(pcm)
                self._read_samples += len(pcm) // 2
                self._read_at = self._clock()
                async with self._segmenting:
                    was = self.segmenter.speaking
                    events = await asyncio.to_thread(self.segmenter.feed, pcm)  # ONNX: off the event loop
                    self._handle(events)
                    if was and not self.segmenter.speaking and not events:
                        self._queue(_DROPPED)  # too short to be an utterance
                    self._tell_speech()
            self._queue(_ENDED)
        except Exception as error:  # noqa: BLE001 - handed to whoever is listening, as the line's error
            self._queue(error)

    def _handle(self, events: list) -> None:
        for event in events:
            if isinstance(event, Interruption):
                if self.on_interruption is not None:
                    self.on_interruption(event)
            elif isinstance(event, PartialCut):
                if self.on_partial is not None or (self._held and self.on_overlap is not None):
                    self._partials.cut(event, over_speaking=self._held)
            else:
                if isinstance(event, Utterance) and self._held:
                    self._said_over(event)
                self._queue(event)

    def _tell_speech(self) -> None:
        """Tell ``on_speech`` if the segmenter has begun or ended an utterance since it was last told."""
        speaking = self.segmenter.speaking
        if speaking != self._speaking:
            self._speaking = speaking
            if self.on_speech is not None:
                self.on_speech(speaking)

    def _said_over(self, utterance: Utterance) -> None:
        """A line said over speaking has ended, and speaking goes on: hear only someone talking over it again;
        and recognize the line now, if speaking's caller is to decide on it."""
        if not self.segmenter.held:
            self._handle(self.segmenter.hold(self._observe))
        if self.on_overlap is not None:
            task = asyncio.get_running_loop().create_task(self._early_line(utterance))
            task.add_done_callback(lambda done: done.cancelled() or done.exception())  # retrieved, if let go
            self._early[utterance.number] = task

    async def _early_line(self, utterance: Utterance) -> Transcript:
        transcript = await self.asr.transcribe(utterance.pcm)
        heard = self._heard(utterance, transcript, False)
        if heard is not None and self.on_overlap is not None and utterance.number not in self._let_go:
            self.on_overlap(heard, utterance.number)
        return transcript

    def _partial(self, partial: Partial) -> None:
        if partial.utterance in self._let_go:
            return
        if self.on_partial is not None:
            self.on_partial(partial)
        if partial.over_speaking and self.on_overlap is not None:
            self.on_overlap(partial, partial.utterance)

    def _waiting_text(self) -> str | None:
        """Parakeet's text of the unfinished line waiting for its rest, if one is."""
        return self._unfinished[1].text if self._unfinished is not None else None

    def let_go(self, utterance: int) -> None:
        """Utterance number ``utterance``, said over speaking, is not to be a line: what the person said was
        not for the application (speaking carries on, by its caller's answer)."""
        self._let_go.add(utterance)
        if (early := self._early.pop(utterance, None)) is not None:
            early.cancel()

    def _forget_early(self) -> None:
        for task in self._early.values():
            task.cancel()
        self._early.clear()

    @property
    def barge_in(self):
        """Who may talk over the application while it speaks: the segmenter's `BargeIn`, or None."""
        return self.segmenter.profile.barge_in

    async def hold(self, observe: bool = False) -> None:
        """The application is about to speak with barge-in: only someone talking over it is heard. With
        ``observe``, that is reported and never taken over as a line (`barge_in.OBSERVE`)."""
        async with self._segmenting:
            self._held, self._observe = True, observe
            self._handle(self.segmenter.hold(observe))
            self._tell_speech()

    async def release(self) -> None:
        """The application has stopped speaking: hear as ever. Speech under way is kept as the next line."""
        async with self._segmenting:
            self._held = False
            self._handle(self.segmenter.release())
            self._tell_speech()

    async def _watch(self) -> None:
        """Judge the stream's health twice a second; say when it changes; reopen the stream when it is due."""
        state = OK
        while True:
            await asyncio.sleep(CHECK_SECONDS)
            if self._looking:
                continue
            verdict = await self.health.check(speaking=self._held, capturing=self.segmenter.speaking)
            if verdict.state != state:
                state = verdict.state
                self._report(verdict.state, verdict.detail)
            if verdict.restart:
                self._report(verdict.state, f"{verdict.detail}; reopening the stream")
                try:
                    await self._reopen()
                except Exception as error:  # noqa: BLE001 - it cannot be opened: hearing ends, saying why
                    self._queue(error)
                    return
                self.health.restarted()
            elif self._stopped is not None and self.health.exhausted:  # it ended, and no reopening is left
                self._queue(self._stopped)
                return

    async def _reopen(self) -> None:
        """Close the microphone and open it again, with a fresh segmenter for the new stream. A microphone
        that is missing is reported, and looked for again until it is back."""
        self._openings += 1
        self._ready.clear()
        try:
            await self.microphone.close()
            async with self._segmenting:
                self.segmenter = self.vad.segmenter()
                self._read_samples = 0
                self._let_go.clear()  # a new stream numbers its utterances afresh
                self._forget_early()
                self._tell_speech()
            await self._open_when_there()
            self._stopped = None
        finally:
            self._ready.set()

    async def _open_when_there(self) -> None:
        missing = ""
        self._looking = True
        try:
            while True:
                try:
                    await self.microphone.open()
                except pipewire.DeviceMissing as error:
                    if str(error) != missing:
                        missing = str(error)
                        self._report(MISSING, missing)
                    await asyncio.sleep(MISSING_RETRY_SECONDS)
                    continue
                if missing:
                    self._report(OK, f"{self.microphone.description} is back")
                return
        finally:
            self._looking = False

    def _report(self, state: str, detail: str) -> None:
        if self._on_health is not None:
            self._on_health(state, detail)

    def _queue(self, item: object) -> None:
        if self._waiting.qsize() >= MAX_WAITING:
            self._waiting.get_nowait()
        self._waiting.put_nowait(item)

    async def _next(self) -> object:
        while True:
            item = await self._waiting.get()  # cancelled, it takes nothing from the queue
            if isinstance(item, Exception):
                self._ended = True  # the microphone's reader has stopped: nothing more will come
                raise item
            if not (isinstance(item, Utterance) and item.number in self._let_go):
                return item

    def __aiter__(self) -> "Hearing":
        return self

    async def __anext__(self) -> Heard:
        """The next line. A wait for it may be cancelled (a timeout, say): hearing is left as it was, and
        the next wait goes on where that one stopped, with nothing lost. An utterance Parakeet cannot
        recognize raises `ASRError` and is skipped; the next wait goes on with the one after it."""
        while True:
            if self._to_recognize is None:
                if self._unfinished is not None:
                    if not await self._rest_came(
                        self._unfinished[0]
                    ):  # nothing more came: the line as it was heard
                        line, self._unfinished = self._unfinished, None
                        if heard := self._heard(*line):
                            return heard
                    continue
                if self._ended:
                    raise StopAsyncIteration
                item = await self._next()
                if item is _ENDED:
                    self._ended = True
                elif isinstance(item, Utterance):  # not one too short to count (dropped)
                    self._to_recognize = (item, False)
                continue
            utterance, joining = self._to_recognize
            try:
                transcript = await self._transcribe(utterance, joining)
            except ASRError as error:
                self._to_recognize = None  # skipped
                if self._on_recognition_error is None:
                    raise
                self._on_recognition_error(error)
                continue
            except Exception:
                self._to_recognize = None  # not to be tried again: it would fail the same way
                raise
            # Let go only once it is recognized: a cancellation (a CancelledError, which no `except` here
            # catches) leaves it to be tried again. Asking the task whether it is being cancelled is not the
            # same: a task that once swallowed a cancellation says so for good, and every line came twice.
            self._to_recognize = None
            if self._waits(utterance, transcript):
                self._unfinished = (utterance, transcript, joining)
            elif heard := self._heard(utterance, transcript, joining):
                return heard

    async def _transcribe(self, utterance: Utterance, joining: bool) -> Transcript:
        """Parakeet's text of ``utterance``: recognized already, if it was said over speaking."""
        early = None if joining else self._early.get(utterance.number)
        if early is None:
            return await self.asr.transcribe(utterance.pcm)
        transcript = await asyncio.shield(early)  # a cancelled wait leaves it to be taken next time
        self._early.pop(utterance.number, None)
        return transcript

    async def _rest_came(self, first: Utterance) -> bool:
        """Whether the rest of the unfinished line came within its wait; if it did, the two are to be
        recognized again as one."""
        rest = await self._rest_of(first)
        if rest is _ENDED:
            self._ended = True
        if not isinstance(rest, Utterance):
            return False
        self._to_recognize, self._unfinished = (joined(first, rest), True), None
        return True

    def _waits(self, utterance: Utterance, transcript: Transcript) -> bool:
        """Whether this line should wait for the rest of it: it is unfinished, and the wait is not over."""
        if not self.wait_for_rest_ms or sounds_finished(transcript.text):
            return False
        if (
            self.wake_required
            and self.wake
            and self.wake.prompt(without_filled_pauses(transcript.text)) is None
        ):
            return False  # not addressed: what follows may be ("Juniper, ..."), and must begin its own line
        left = self.at(utterance.last_speech) + self.wait_for_rest_ms / 1000 - self._clock()
        return left > 0 or self.segmenter.speaking

    async def _rest_of(self, first: Utterance) -> object:
        """The next utterance, if it begins within the wait (and however long it then goes on); else None."""
        deadline = self.at(first.last_speech) + self.wait_for_rest_ms / 1000
        while True:
            try:
                item = await asyncio.wait_for(self._next(), max(0.0, deadline - self._clock()))
            except TimeoutError:
                if not self.segmenter.speaking:
                    return None
                item = await self._next()  # speech began within the wait: see whether it becomes a line
            if item is not _DROPPED or self._clock() >= deadline:
                return None if item is _DROPPED else item

    def _heard(self, utterance: Utterance, transcript: Transcript, joining: bool) -> Heard | None:
        text = without_filled_pauses(transcript.text)
        if not text:
            return None
        began, ended = self.at(utterance.onset), self.at(utterance.last_speech)
        prompt = self.wake.prompt(text) if self.wake else None
        addressed = None if self.wake is None else prompt is not None
        heard_at = self._clock()
        return Heard(
            transcript.text, text, utterance, transcript, began, ended, heard_at, joining, addressed, prompt
        )

"""Voice activity detection: Silero VAD cuts a microphone stream into utterances, one for each thing said.

A microphone hears everything: speech, breathing, the room. Speech recognition wants one utterance at a
time, from just before the first word to just after the last. Silero VAD (an ONNX model, on the CPU) gives
the probability that each 512-sample window (32 ms at 16 kHz) is speech. Speech begins at the first window
at or above the threshold; it ends once the probability has stayed below the threshold less 0.15 (Silero's
own hysteresis) for the end-of-utterance silence. The 300 ms before the first speech window are kept (the
pre-roll), so a soft first sound is not cut off; an utterance with less than 250 ms of speech is a cough or a
click, and is let go.

Every position is a sample count from the start of the stream; nothing assumes a frame size, so the stream
can arrive in pieces of any length. While the application speaks, the segmenter is held (`hold`, `release`):
nothing starts an utterance then, unless the profile's barge-in hears someone talking over it (`barge_in`).

With ``partial_every_ms``, the utterance so far is cut as a `PartialCut` that often while speech goes on, once
it has 250 ms of speech, for a transcript shown as it is spoken (see `partials`). Never in silence, so a
partial's recognition is over before the end-of-utterance silence is, and never holds up the whole line's.
Speech captured over the application, from a candidate's pre-roll, is cut so too.

The model is fetched by setups/silero.sh, pinned by release and checksum. Needs the `vad` extra (ONNX
Runtime).
"""

import hashlib
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..audio import HEARING_RATE as SAMPLE_RATE
from ..servers import SETUP, silero_model
from .barge_in import CANDIDATE, CONFIRMED, KEPT, BargeIn, BargeInDetector, Interruption

SILERO_RELEASE = "v6.2.1"  # the ONNX file is the same in v6.2 through v6.2.3
SILERO_SHA256 = "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3"
WINDOW = 512  # samples Silero hears at once at 16 kHz
CONTEXT = 64  # samples of the window before, which the model also hears


class VadUnavailable(RuntimeError):
    """Silero VAD cannot run: no model file, a wrong one, or no ONNX Runtime."""


class SileroModel:
    """Silero VAD on ONNX Runtime: a speech probability for each 512-sample window, in order.

    The model is stateful: it remembers the windows before. `reset` begins a new stream.
    """

    def __init__(self, path: Path | None = None) -> None:
        path = path or silero_model()
        try:
            import onnxruntime
        except ImportError as error:
            raise VadUnavailable("ONNX Runtime is not installed: install speech-basis[vad].") from error
        try:
            data = path.read_bytes()
        except OSError as error:
            raise VadUnavailable(f"No Silero VAD model at {path}; set it up with: {SETUP}") from error
        digest = hashlib.sha256(data).hexdigest()
        if digest != SILERO_SHA256:
            raise VadUnavailable(f"{path} is not Silero VAD {SILERO_RELEASE} (sha256 {digest[:12]}…).")
        options = onnxruntime.SessionOptions()
        options.inter_op_num_threads = options.intra_op_num_threads = 1  # 0.15 ms a window on Thor's CPU
        options.log_severity_level = 3  # its GPU discovery warns on Jetson's DRM devices
        self._session = onnxruntime.InferenceSession(data, options, providers=["CPUExecutionProvider"])
        self._rate = np.array(SAMPLE_RATE, dtype=np.int64)
        self.version = f"silero-vad {SILERO_RELEASE} (sha256 {SILERO_SHA256[:12]})"
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros(CONTEXT, dtype=np.float32)

    def __call__(self, window: np.ndarray) -> float:
        x = np.concatenate((self._context, window))[None, :]
        out, state = self._session.run(None, {"input": x, "state": self._state, "sr": self._rate})
        self._state, self._context = np.asarray(state), window[-CONTEXT:]
        return float(np.asarray(out)[0, 0])


@dataclass(frozen=True)
class SileroProfile:
    """Where speech begins and ends. These are starting values; each is a trade (see the module's text)."""

    threshold: float = 0.5  # a window this likely or more is speech
    end_silence_ms: int = 500  # below the off threshold this long ends the utterance
    pre_roll_ms: int = 300  # kept from before the first speech window
    min_speech_ms: int = 250  # fewer speech windows than this is not an utterance (Silero's own default)
    max_ms: int = 12000  # a longer utterance is cut here
    partial_every_ms: int = 0  # while speech goes on, the utterance so far this often (0: never)
    barge_in: BargeIn | None = BargeIn()  # while held, who may talk over the application; None: nobody

    @property
    def off_threshold(self) -> float:
        """Silero's hysteresis: silence begins only below this."""
        return max(self.threshold - 0.15, 0.01)


@dataclass(frozen=True)
class PartialCut:
    """The utterance so far, while it is spoken: ``number`` is the utterance it is part of, and ``at`` the
    stream sample it was cut at."""

    number: int
    pcm: bytes
    at: int


@dataclass(frozen=True)
class Utterance:
    """One thing said: its 16-bit mono PCM at 16 kHz, and where it lay in the stream (in samples)."""

    number: int
    pcm: bytes
    start: int  # its first sample, pre-roll included
    onset: int  # where Silero first called it speech
    last_speech: int  # the end of the last window it called speech
    end: int  # one past its last sample: where the end-of-utterance silence ran out
    voiced: int  # samples called speech
    peak: float  # the highest speech probability

    @property
    def seconds(self) -> float:
        return len(self.pcm) / 2 / SAMPLE_RATE


class SileroSegmenter:
    """Cuts a 16 kHz, 16-bit mono stream into utterances where Silero VAD hears speech.

    `feed` it the stream in pieces of any size; it returns the utterances those pieces completed, and, while
    held with barge-in, `Interruption` events. `speaking` is True from the first speech window until the
    utterance ends. A hold without barge-in drops an utterance under way: half a sentence is not a turn.
    """

    def __init__(
        self, model: Callable[[np.ndarray], float], profile: SileroProfile = SileroProfile()
    ) -> None:
        self._model, self._p = model, profile
        self._reset_model()
        ms = SAMPLE_RATE // 1000
        self._pre_roll = 2 * profile.pre_roll_ms * ms  # bytes
        self._end = math.ceil(profile.end_silence_ms * ms / WINDOW) * WINDOW  # whole windows of silence
        self._min = profile.min_speech_ms * ms
        self._max = profile.max_ms * ms
        self.samples = 0  # processed from the start of the stream
        self._pending = b""
        self._recent = b""  # pre-roll while quiet: whole windows, never more than pre-roll and one window
        self._speech: bytearray | None = None
        self._start = self._onset = self._last = self._voiced = 0
        self._silent_since: int | None = None
        self._peak = 0.0
        self._count = 0
        self._held = False
        self._observing = False  # held only to watch: nothing said over the application is taken over
        # With barge-in: the interruption detector, the pre-roll it keeps while held (in `_recent`, with the
        # run that begins a candidate), and the audio since a candidate began, until it lapses or is an
        # utterance.
        self._barge = BargeInDetector(profile.barge_in, WINDOW) if profile.barge_in is not None else None
        windows = profile.barge_in.windows if profile.barge_in is not None else 1
        self._held_recent = self._pre_roll + 2 * WINDOW * max(1, windows)
        self._captured: bytearray | None = None
        self._carried = False  # a line under way at the hold is a candidate, not yet announced
        self._any_length = False  # begun by an interruption: handed on however short
        self._partial_every = profile.partial_every_ms * ms
        self._partial_at = 0  # stream sample of the utterance's last partial, or of its start
        self._captured_voiced = 0  # samples called speech in what is captured over the application

    @property
    def speaking(self) -> bool:
        return self._speech is not None

    @property
    def held(self) -> bool:
        return self._held

    @property
    def under_way(self) -> int | None:
        """The number of the utterance being heard, or being captured over the application; None between
        them. A partial of any other is late, and let go."""
        if self._speech is not None:
            return self._count
        return self._count + 1 if self._held and self._captured is not None else None

    @property
    def profile(self) -> SileroProfile:
        return self._p

    @property
    def end_silence_samples(self) -> int:
        """The end-of-utterance silence as it is measured: whole windows."""
        return self._end

    def _reset_model(self) -> None:
        reset = getattr(self._model, "reset", None)
        if reset is not None:
            reset()

    def hold(self, observe: bool = False) -> list:
        """The application is about to speak: hear nothing as speech until `release`.

        With ``observe``, interruptions are detected and reported as ever, but none is taken over: a confirmed
        one goes on until it lapses, and what was said is let go (`barge_in.OBSERVE`).

        With barge-in, an utterance under way is not dropped: it is a candidate interruption from its own
        onset, pre-roll and all (`BargeInDetector.carry`), announced with the first window held. Without this,
        a line begun while the application's reply was being made lost its start (the cooldown, then 300 ms of
        pre-roll) and was heard as its last few words.
        """
        if not self._held:
            barge = self._barge
            if barge is not None:
                barge.begin(self.samples)
            self._captured, self._any_length = None, False
            if barge is not None and self._speech is not None:
                barge.carry(self._onset, self._peak)
                self._captured, self._captured_voiced = self._speech, self._voiced
                self._count -= 1  # it keeps its number when it is taken over
                self._carried = True
            self._held, self._observing = True, observe
            self._speech, self._silent_since, self._recent = None, None, b""
        return []

    def release(self) -> list:
        """The application has stopped speaking: hear again at once, and afresh. An interruption candidate
        under way is kept: it is the next utterance's start."""
        if not self._held:
            return []
        self._held, self._carried = False, False
        if self._observing:  # only watched: what was said over the application is let go
            self._observing, self._captured = False, None
            if self._barge is not None:
                self._barge.drop()
        if self._barge is not None and self._captured is not None:
            return [self._take_over(self._barge, self._captured, KEPT)]
        self._reset_model()
        return []

    def feed(self, pcm: bytes) -> list:
        """More of the stream; the utterances (and, while held, interruptions) it completed, in order."""
        data = self._pending + pcm
        whole = len(data) // (2 * WINDOW) * 2 * WINDOW
        self._pending = data[whole:]
        events: list = []
        for at in range(0, whole, 2 * WINDOW):
            self._window(data[at : at + 2 * WINDOW], events)
        return events

    def _window(self, raw: bytes, utterances: list) -> None:
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        probability = self._model(samples)
        self.samples += WINDOW
        speech = probability >= self._p.threshold
        if self._held:
            if self._barge is not None:
                self._listen_over(self._barge, raw, probability, utterances)
            return
        if self._speech is None:
            self._recent = (self._recent + raw)[-(self._pre_roll + 2 * WINDOW) :]
            if speech:
                self._speech, self._recent = bytearray(self._recent), b""
                self._start = self.samples - len(self._speech) // 2
                self._onset, self._last, self._voiced = self.samples - WINDOW, self.samples, WINDOW
                self._silent_since, self._peak = None, probability
                self._partial_at = self.samples
                self._count += 1
            return
        self._speech += raw
        speaking = self._speech
        self._peak = max(self._peak, probability)
        if speech:
            self._voiced += WINDOW
            self._last, self._silent_since = self.samples, None
        elif probability < self._p.off_threshold and self._silent_since is None:
            self._silent_since = self.samples - WINDOW
        silent = self._silent_since is not None and self.samples - self._silent_since >= self._end
        if silent or len(speaking) // 2 >= self._max:
            self._finish(utterances)
        elif speech and self._partial_due(self._voiced):
            utterances.append(PartialCut(self._count, bytes(speaking), self.samples))

    def _partial_due(self, voiced: int) -> bool:
        """Whether the utterance so far is cut as a partial now: one is due, and it has enough speech."""
        if (
            not self._partial_every
            or voiced < self._min
            or self.samples - self._partial_at < self._partial_every
        ):
            return False
        self._partial_at = self.samples
        return True

    def _listen_over(self, barge: BargeInDetector, raw: bytes, probability: float, events: list) -> None:
        """Held, and someone may be talking over the application: keep what they say until it is decided."""
        if self._carried:  # the line under way at the hold: a candidate from its own onset
            self._carried = False
            events.append(Interruption(CANDIDATE, barge.start, self._count + 1, self.samples))
        speech = probability >= self._p.threshold
        if self._captured is not None:
            self._captured += raw
            self._captured_voiced += WINDOW if speech else 0
        else:
            self._recent = (self._recent + raw)[-self._held_recent :]
        for stage in barge.window(self.samples, probability):
            if stage == CANDIDATE:
                self._captured, self._recent = bytearray(self._recent), b""
                self._captured_voiced, self._partial_at = 0, self.samples
                events.append(Interruption(CANDIDATE, barge.start, self._count + 1, self.samples))
            elif stage == CONFIRMED and self._observing:  # reported, not taken over: its audio is let go
                self._captured, self._recent = None, b""
                barge.observed()
                events.append(Interruption(CONFIRMED, barge.start, self._count + 1, self.samples))
            elif stage == CONFIRMED:
                assert self._captured is not None  # a candidate holds its audio from the moment it begins
                events.append(self._take_over(barge, self._captured, CONFIRMED))
            else:
                captured, self._captured = self._captured, None
                self._recent = bytes(captured or b"")[-self._held_recent :]
                events.append(Interruption(stage, barge.start, self._count + 1, self.samples))
        captured = self._captured
        if self._held and captured is not None and speech and self._partial_due(self._captured_voiced):
            events.append(PartialCut(self._count + 1, bytes(captured), self.samples))

    def _take_over(self, barge: BargeInDetector, speech: bytearray, stage: str) -> Interruption:
        """The candidate's audio, pre-roll and all, is an utterance under way now: the hold is over."""
        self._held, self._captured, self._recent = False, None, b""
        self._speech, self._any_length = speech, True
        self._start = self.samples - len(speech) // 2
        self._onset, self._last, self._voiced = barge.start, self.samples, barge.voiced
        self._silent_since, self._peak = None, barge.peak
        self._count += 1
        barge.drop()
        return Interruption(stage, self._onset, self._count, self.samples)

    def _finish(self, utterances: list) -> None:
        speech, self._speech = self._speech, None
        assert speech is not None
        any_length, self._any_length = self._any_length, False
        if self._voiced < self._min and not any_length:
            return
        utterances.append(
            Utterance(
                self._count,
                bytes(speech),
                self._start,
                self._onset,
                self._last,
                self.samples,
                self._voiced,
                self._peak,
            )
        )


class SileroVAD:
    """Silero VAD, ready to listen: the model, loaded once, and the profile each new stream is cut with."""

    def __init__(self, path: Path | None = None, profile: SileroProfile = SileroProfile()) -> None:
        self.model = SileroModel(path)
        self.profile = profile

    def segmenter(self) -> SileroSegmenter:
        """A segmenter for a new stream: the model's memory of the last one is cleared."""
        return SileroSegmenter(self.model, self.profile)

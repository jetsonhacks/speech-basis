"""Phonon text-to-speech over HTTP: one sentence in, its audio out in pieces as Phonon makes them.

`TTS` is what speaking needs of any speech model: a sentence's audio, 16-bit mono PCM at 24 kHz, in pieces
as it is made, the making stopped when the stream is left. `PhononTTS` is the library's; an application can
put its own in front of it (one that answers a sentence it has kept from before, say) or bring another.

Phonon makes speech one 80 ms frame at a time, and its server (setups/phonon_server.py) sends each frame as
soon as it is made: newline-delimited JSON events, ``audio`` with base64 16-bit PCM at 24 kHz, then ``done``,
or ``error``. So the first sound can play long before the sentence is finished. This client turns those
events into PCM pieces, ready for the speaker.

Each sentence's audio has two edges to trim (`Edges`). It begins with a click, the decoder starting (the
same samples, peaking near -43 dBFS, every time), then 0.1-0.2 s of quiet; it ends with 0.6-0.75 s of
silence. Played as made, sentence after sentence, that is a pop and a pause of most of a second between each:
a person pauses for about a third of one. So the quiet before the first sound is dropped, click and all, but
for a moment with a short fade-in; and after the last sound, a fifth of a second is kept. Pauses within a
sentence are kept.
"""

import base64
import json
import uuid
from collections.abc import AsyncIterator
from typing import Protocol, Self

import httpx
import numpy as np

from ..audio import SPEAKING_RATE as SAMPLE_RATE
from ..servers import PHONON, Server

DEFAULT_VOICE = "Zoey"  # Phonon's first voice, the one its server primes: its catalog name (`voices`)
GAIN_DB = -3.0  # Phonon speaks near -21 dBFS RMS, peaks at or under -1.6: one level for every piece
SOUND_DB = -45.0  # a 10 ms window louder than this is sound: speech reaches it at once, the click does not
WINDOW = SAMPLE_RATE // 100  # 10 ms
BEFORE = SAMPLE_RATE // 20  # 50 ms of quiet kept before a sentence's first sound
AFTER = SAMPLE_RATE // 5  # 200 ms of silence kept after its last
FADE = SAMPLE_RATE // 100  # 10 ms, in at the start of what is kept and out at its end
GATHER = SAMPLE_RATE // 5  # 200 ms of sound in hand before any is played: see `Edges`


class TTSError(RuntimeError):
    """The speech server could not be reached, refused, or reported a failure. The message says which."""


class TTS(Protocol):
    """What speaking makes speech with. Used as an async context manager, open while speaking is."""

    async def __aenter__(self) -> Self: ...

    async def __aexit__(self, *_: object) -> None: ...

    def stream(self, text: str) -> AsyncIterator[bytes]:
        """``text`` (one sentence) as 16-bit mono PCM at 24 kHz, in pieces as it is made. Leaving the loop
        early (or being cancelled) stops the making."""
        ...


class PhononTTS:
    """A Phonon server, speaking in one of its voices.

    Use it as an async context manager, so its HTTP connections are opened once and closed at the end.
    """

    def __init__(self, server: Server = PHONON, voice: str = DEFAULT_VOICE, gain_db: float = GAIN_DB) -> None:
        self.server, self.voice, self.gain_db = server, voice, gain_db
        self._client: httpx.AsyncClient | None = None

    async def __aenter__(self) -> "PhononTTS":
        # A long sentence's stream takes as long as it takes, up to a minute between pieces; connecting does
        # not.
        self._client = httpx.AsyncClient(base_url=self.server.url, timeout=httpx.Timeout(10.0, read=60.0))
        return self

    async def __aexit__(self, *_) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            raise RuntimeError(
                "Use PhononTTS as an async context manager: async with PhononTTS() as tts: ..."
            )
        return self._client

    async def stream(self, text: str, request_id: str | None = None) -> AsyncIterator[bytes]:
        """Speak ``text`` (one sentence): its 16-bit mono PCM at 24 kHz, in pieces, as each is made.

        Raises TTSError if the server cannot be reached, refuses the text, fails part way, or stops before
        its ``done``. Leaving the loop early (or being cancelled) asks the server to stop making the rest.
        """
        request_id = request_id or uuid.uuid4().hex
        body = {"text": text, "voice": self.voice, "id": request_id}
        ended, edges = False, Edges()
        try:
            async with self.client.stream("POST", "/v1/stream/speak", json=body) as reply:
                if reply.status_code != 200:
                    raise TTSError(_detail(await reply.aread()) or self._refused(reply.status_code))
                async for line in reply.aiter_lines():
                    if not line:
                        continue
                    event = self._event(line)
                    if event.get("type") == "audio":
                        if pcm := edges.feed(self._pcm(event.get("pcm", ""))):
                            yield pcm
                    elif event.get("type") == "error":
                        raise TTSError(str(event.get("detail") or f"{self.server.name} failed."))
                    elif event.get("type") == "done":
                        ended = True
        except httpx.HTTPError as error:
            raise self._unreachable() from error
        finally:
            if not ended:
                await self.cancel(request_id)
        if not ended:
            raise TTSError(f"{self.server.name} stopped before the sentence was complete.")
        if pcm := edges.end():
            yield pcm

    async def cancel(self, request_id: str) -> None:
        """Ask the server to stop making ``request_id``'s speech; never raises."""
        try:
            await self.client.post("/v1/cancel", json={"id": request_id}, timeout=2.0)
        except (httpx.HTTPError, RuntimeError):
            pass

    def _pcm(self, encoded: object) -> bytes:
        try:
            raw = base64.b64decode(str(encoded), validate=True)
            samples = np.frombuffer(raw, dtype="<i2").astype(np.float32)  # an odd length is not 16-bit PCM
        except ValueError as error:  # binascii.Error is a ValueError
            raise TTSError(f"{self.server.name} sent audio this library cannot read.") from error
        samples *= np.float32(10 ** (self.gain_db / 20))
        return np.clip(samples, -32768, 32767).astype("<i2").tobytes()

    def _event(self, line: str) -> dict:
        try:
            event = json.loads(line)
        except ValueError as error:
            raise TTSError(f"{self.server.name} sent something this library cannot read.") from error
        if not isinstance(event, dict):
            raise TTSError(f"{self.server.name} sent something this library cannot read.")
        return event

    def _unreachable(self) -> TTSError:
        return TTSError(
            f"{self.server.name} is not reachable at {self.server.url}. Start it with: {self.server.start}"
        )

    def _refused(self, status: int) -> str:
        return f"{self.server.name} refused ({status})."


class Edges:
    """One sentence's audio, piece by piece, with its edges trimmed (see the module's text).

    Quiet before the first sound is held until the sound comes, then dropped but for `BEFORE`; quiet after a
    sound is held until more sound comes, and at the end, all but `AFTER` of it is dropped. A piece may hold
    sound and quiet both (the server sends what has been made since its last piece, up to a second or more),
    so each piece is judged 10 ms at a time.

    Nothing is played until `GATHER` of it is in hand. Phonon's first piece with sound is often 60 ms long,
    and its next comes 50-70 ms later: played at once, the speaker ran dry for a few milliseconds just as the
    reply began, in 3 of 12 short replies. The quiet the trim drops had covered that."""

    def __init__(self) -> None:
        self._before = np.zeros(0, np.int16)  # the latest quiet, while no sound has come yet
        self._held: list[np.ndarray] = []  # quiet since the last sound, once one has come
        self._sounded = False
        self._gathered: bytes | None = b""  # what is trimmed, until GATHER of it; None once it flows

    def feed(self, pcm: bytes) -> bytes:
        """What of ``pcm`` can be played now: b"" while it is quiet that may turn out to be an edge, or while
        too little has come to begin."""
        trimmed = self._trimmed(pcm)
        if self._gathered is None:
            return trimmed
        self._gathered += trimmed
        if len(self._gathered) < GATHER * 2:  # 16-bit samples
            return b""
        gathered, self._gathered = self._gathered, None
        return gathered

    def end(self) -> bytes:
        """The sentence is complete: what was gathered, if it never reached `GATHER`, and what is kept of the
        silence after its last sound."""
        gathered, self._gathered = self._gathered or b"", None
        held = np.concatenate([np.zeros(0, np.int16), *self._held])
        if not self._sounded or not len(held):
            return gathered
        return gathered + _faded(held[:AFTER], into=False).tobytes()

    def _trimmed(self, pcm: bytes) -> bytes:
        samples = np.frombuffer(pcm, "<i2")
        sound = _sound(samples)
        if sound is None:
            if self._sounded:
                self._held.append(samples)
            else:
                self._before = np.concatenate([self._before, samples])[-BEFORE:]
            return b""
        first, last = sound
        if self._sounded:
            played = np.concatenate([*self._held, samples[:last]])
        else:
            kept = np.concatenate([self._before, samples[:first]])[-BEFORE:]
            played = _faded(np.concatenate([kept, samples[first:last]]), into=True)
            self._sounded = True
        self._held = [samples[last:]]  # quiet after the piece's last sound, until more comes
        return played.tobytes()


def _sound(samples: np.ndarray) -> tuple[int, int] | None:
    """Where sound begins and ends in ``samples``: the first and last 10 ms windows (the last may be shorter)
    louder than `SOUND_DB`; None if none is."""
    if not len(samples):
        return None
    starts = np.arange(0, len(samples), WINDOW)
    sizes = np.diff(np.append(starts, len(samples)))
    power = np.add.reduceat((samples.astype(np.float32) / 32768) ** 2, starts) / sizes
    loud = np.flatnonzero(power > 10 ** (SOUND_DB / 10))
    if not len(loud):
        return None
    return int(starts[loud[0]]), int(starts[loud[-1]] + sizes[loud[-1]])


def _faded(samples: np.ndarray, into: bool) -> np.ndarray:
    """``samples`` faded in over their first `FADE`, or out over their last."""
    n = min(FADE, len(samples))
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    shaped = samples.astype(np.float32)
    if into:
        shaped[:n] *= ramp
    else:
        shaped[len(shaped) - n :] *= ramp[::-1]
    return shaped.astype("<i2")


def _detail(payload: bytes) -> str:
    try:
        detail = json.loads(payload).get("detail")
    except (ValueError, AttributeError):
        return ""
    return str(detail) if detail else ""

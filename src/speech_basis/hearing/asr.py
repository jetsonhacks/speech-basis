"""Parakeet speech recognition over HTTP: one utterance in, its text out.

The utterance is sent whole, as a 16 kHz WAV, to the Parakeet server (setups/parakeet_server.py). The server
also gates silence (a recording quieter than -38 dBFS comes back as no text) and repetition loops, the
hallucinations a speech model makes of noise, so both come back as empty text.
"""

import time
from dataclasses import dataclass

import httpx

from ..audio import HEARING_RATE as SAMPLE_RATE
from ..audio import wav_from_pcm
from ..servers import PARAKEET, Server


class ASRError(RuntimeError):
    """The speech server could not be reached or answered unusably. The message says which."""


@dataclass(frozen=True)
class Transcript:
    """What the speech server heard, and how long it took."""

    text: str
    round_trip_ms: float  # sending the recording until the answer arrived
    model_ms: float | None = None  # the model alone, as the server measured it
    model: str = ""  # as the server names it
    level_db: float | None = None  # the recording's level as the server measured it (its silence gate)


class ParakeetASR:
    """A Parakeet server. Use it as an async context manager, so its connection is opened once."""

    def __init__(self, server: Server = PARAKEET, timeout: float = 30.0) -> None:
        self.server, self._timeout = server, timeout
        self._client: httpx.AsyncClient | None = None

    async def __aenter__(self) -> "ParakeetASR":
        self._client = httpx.AsyncClient(base_url=self.server.url, timeout=self._timeout)
        return self

    async def __aexit__(self, *_) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def transcribe(self, pcm: bytes) -> Transcript:
        """The text of ``pcm`` (16-bit mono at 16 kHz), with the round trip and the model's own time."""
        if self._client is None:
            raise RuntimeError(
                "Use ParakeetASR as an async context manager: async with ParakeetASR() as asr: ..."
            )
        name = self.server.name
        started = time.perf_counter()
        try:
            reply = await self._client.post(
                "/v1/transcribe",
                content=wav_from_pcm(pcm, SAMPLE_RATE),
                headers={"Content-Type": "audio/wav"},
            )
        except httpx.HTTPError as error:
            raise ASRError(
                f"{name} is not reachable at {self.server.url}. Start it with: {self.server.start}"
            ) from error
        if reply.status_code != 200:
            raise ASRError(f"{name} rejected the recording ({reply.status_code}).")
        try:
            body = reply.json()
        except ValueError:
            body = None
        if not isinstance(body, dict) or not isinstance(body.get("text"), str):
            raise ASRError(f"{name} returned an answer this library cannot read.")
        text: str = body["text"]
        ms, level = body.get("ms"), body.get("level_db")
        return Transcript(
            text.strip(),
            1000 * (time.perf_counter() - started),
            float(ms) if isinstance(ms, (int, float)) else None,
            str(body.get("model") or ""),
            float(level) if isinstance(level, (int, float)) else None,
        )

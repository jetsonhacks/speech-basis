"""Serve Gradium Phonon text-to-speech as a stream of audio, so it can be played as it is made.

Phonon makes speech one 80 ms frame at a time on the CPU. ``POST /v1/stream/speak``
``{text, voice, id?}`` answers newline-delimited JSON: ``audio`` events (base64 16-bit mono PCM
at 24 kHz, with ``t``, seconds since the request), then ``done`` with the take's statistics, or
``error``. ``POST /v1/cancel`` ``{id}`` stops a request's generation at its next frame.

Speech is made in a thread of its own, one request at a time, and handed to the response through a queue. When
the response ends for any reason, including a client that closes the connection mid-sentence (a person
talking over the reply), that thread is told to stop, and it stops at its next frame and lets the next request
in. Without this, an abandoned stream would hold the server, and every later request would wait.

The voices are gradium/phonon-voices' English ones, each named "Name — American female",
"Name — British male" or "Name — character", in the catalog's own order. ``GET /v1/voices``
lists them, with each voice's age and the catalog's own words for it ("Adult. Playful,
upbeat…") in ``descriptions``. A voice is asked for by that name or by its catalog name ("Zoey"),
which is how the library names it (speech_basis.speaking.voices, read from the same catalog). The
runtime keeps the primed prompt of its last 16 voices; the first is primed at start, so the first
request is as fast as the rest.

Run by setups/phonon.sh:
    python phonon_server.py --model <model directory> --catalog <catalog directory> --port 8747
"""

import argparse
import base64
import json
import queue
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

SAMPLE_RATE = 24000
MAX_CHARS = 1000
LOCALES = {"en-us": "American", "en-gb": "British"}


class Speak(BaseModel):
    text: str
    voice: str
    id: str = ""


class Cancel(BaseModel):
    id: str


def catalog_rows(catalog: Path) -> dict[str, dict]:
    """Each English voice's label, mapped to its catalog row, in the catalog's order."""
    rows = {}
    for line in (catalog / "voices.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row.get("language") != "en" or not (catalog / row["filename"]).is_file():
            continue
        if row.get("locale") in LOCALES and row.get("gender"):
            label = f"{row['name']} — {LOCALES[row['locale']]} {row['gender']}"
        else:
            label = f"{row['name']} — character"
        rows[label] = row
    return rows


def described(row: dict) -> str:
    """ "Adult. Playful, upbeat…": the voice's age, if the catalog gives one, and its description."""
    parts = [str(row.get(key) or "").strip() for key in ("age", "description")]
    return " ".join(part if part[-1] in ".!?" else f"{part}." for part in parts if part)


def load_model(model_dir: str, catalog: str, quant: str, threads: int, lang: str):
    import ptts  # imported here, so the module can be read without the runtime installed

    ptts.set_num_threads(threads)  # before loading: it sizes the runtime's one thread pool
    return ptts.TTS(model_dir, lang=lang, quant=quant, voice_catalog=catalog)


def pcm16(samples: np.ndarray) -> bytes:
    """16-bit little-endian PCM of float samples, clipped to [-1, 1]."""
    return (
        (np.clip(np.asarray(samples, dtype=np.float32).reshape(-1), -1.0, 1.0) * 32767)
        .astype("<i2")
        .tobytes()
    )


def event(body: dict) -> bytes:
    return (json.dumps(body) + "\n").encode()


class Maker:
    """Makes speech for one request at a time, each in a thread of its own, and knows which are under way.

    Bounded by the requests under way: an id is running from its stream's start to its end, and a cancel is
    kept only for one that is running. A client cancels whenever it stops reading early, often after the
    speech was already made; those cancels are not kept, or the set would grow for as long as it serves.
    """

    def __init__(self, tts, voices: dict[str, str]) -> None:
        self.tts, self.voices = tts, voices
        self.lock = threading.Lock()  # one utterance at a time: its timing is its own, not shared
        self.running: set[str] = set()  # ids being made, or waiting their turn
        self.cancelled: set[str] = set()  # of those, the ones asked to stop

    def start(self, text: str, voice: str, request_id: str, out: queue.Queue, stop: threading.Event) -> None:
        """Begin making ``text``'s speech in a thread: its events go to ``out``, then None at the end."""
        if request_id:
            self.running.add(request_id)
        threading.Thread(target=self._produce, args=(text, voice, request_id, out, stop), daemon=True).start()

    def cancel(self, request_id: str) -> None:
        if request_id in self.running:
            self.cancelled.add(request_id)

    def _frames(self, text: str, voice: str, request_id: str, stop: threading.Event) -> Iterator[np.ndarray]:
        """The take's chunks as they are decoded, stopping early if ``request_id`` is cancelled or ``stop``
        set."""
        with self.tts.stream(text, voice=self.voices[voice]) as audio:
            for chunk in audio:
                if stop.is_set() or (request_id and request_id in self.cancelled):
                    return
                yield chunk

    def _produce(
        self, text: str, voice: str, request_id: str, out: queue.Queue, stop: threading.Event
    ) -> None:
        try:
            with self.lock:
                started = time.perf_counter()
                first, samples = None, 0
                try:
                    for chunk in self._frames(text, voice, request_id, stop):
                        t = time.perf_counter() - started
                        first = t if first is None else first
                        samples += chunk.size
                        pcm = base64.b64encode(pcm16(chunk)).decode()
                        out.put(event({"type": "audio", "pcm": pcm, "t": round(t, 4)}))
                    if stop.is_set():
                        return
                    if (
                        request_id and request_id in self.cancelled
                    ):  # a cancelled request ends at its next frame
                        out.put(event({"type": "error", "detail": "cancelled"}))
                        return
                except Exception as error:  # noqa: BLE001 - reported in the stream, which has begun
                    out.put(event({"type": "error", "detail": str(error)}))
                    return
                finally:
                    self.running.discard(request_id)
                    self.cancelled.discard(request_id)
                done = {
                    "type": "done",
                    "first_audio": round(first, 4) if first is not None else None,
                    "seconds": round(time.perf_counter() - started, 4),
                    "audio_seconds": round(samples / SAMPLE_RATE, 4),
                }
                out.put(event(done))
        finally:
            out.put(None)


def create_app(tts, catalog: str, model_name: str, threads: int, lang: str) -> FastAPI:
    rows = catalog_rows(Path(catalog))
    voices = {label: row["name"] for label, row in rows.items()}
    descriptions = {label: text for label, row in rows.items() if (text := described(row))}
    speakable = {**voices, **{name: name for name in voices.values()}}  # a label, or the catalog's name
    maker = Maker(tts, speakable)
    app = FastAPI(title="Phonon")

    def check(text: str, voice: str) -> str:
        text = text.strip()
        if not text:
            raise HTTPException(status_code=422, detail="no text to speak")
        if len(text) > MAX_CHARS:
            raise HTTPException(status_code=422, detail=f"text is longer than {MAX_CHARS} characters")
        if voice not in speakable:
            raise HTTPException(status_code=422, detail=f"unknown voice “{voice}”")
        return text

    @app.get("/health")
    async def health():
        return {
            "status": "ok",
            "model": model_name,
            "device": tts.device,
            "quant": tts.quant,
            "threads": threads,
            "lang": lang,
            "running": len(maker.running),
            "cancelled": len(maker.cancelled),
        }

    @app.get("/v1/voices")
    async def list_voices():
        return {"model": model_name, "voices": list(voices), "descriptions": descriptions}

    @app.post("/v1/stream/speak")
    async def speak(request: Speak):
        text = check(request.text, request.voice)

        async def events():
            out: queue.Queue = queue.Queue()
            stop = threading.Event()
            maker.start(text, request.voice, request.id, out, stop)
            try:
                while (item := await run_in_threadpool(out.get)) is not None:
                    yield item
            finally:
                stop.set()  # the stream ended, or its client went away: the maker stops at its next frame

        return StreamingResponse(events(), media_type="application/x-ndjson")

    @app.post("/v1/cancel")
    async def cancel(request: Cancel):
        maker.cancel(request.id)
        return {"cancelled": request.id}

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="a Phonon checkpoint directory")
    parser.add_argument("--catalog", required=True, help="a phonon-voices directory with voices.jsonl")
    parser.add_argument("--model-name", default="phonon-31m-en")
    parser.add_argument("--quant", default="q8", help="q8 (the published model.q8.gguf), q4k, or f32")
    parser.add_argument(
        "--threads", type=int, default=8, help="CPU threads; 8 was fastest on Thor's 14 cores"
    )
    parser.add_argument("--lang", default="en", help="the runtime's text normalization: en, or none")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8747)
    args = parser.parse_args()
    model = load_model(args.model, args.catalog, args.quant, args.threads, args.lang)
    first = next(iter(catalog_rows(Path(args.catalog)).values()), None)
    if first:
        model.synth("Hello.", voice=first["name"])  # prime the first voice, so its first request is fast
    app = create_app(model, args.catalog, args.model_name, args.threads, args.lang)
    uvicorn.run(app, host=args.host, port=args.port)

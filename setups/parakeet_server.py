"""Serve Parakeet speech-to-text: NVIDIA's parakeet-tdt-0.6b-v2 as a GGUF on parakeet.cpp (GGML).

It starts parakeet.cpp's own server on a private port and answers the speech contract the
library's recognizer uses: POST /v1/transcribe takes a 16 kHz, 16-bit PCM WAV body and
returns {"text", "seconds", "level_db", "ms", "hallucination", "model"}; quiet recordings
(below --min-level-db) and repetition loops come back as no text; GET /health names the model.
Parakeet takes no prompt. Standard library only, so it needs no venv. parakeet.cpp runs the
same model as NeMo in about a third of the memory. Run by setups/parakeet.sh:
    python3 parakeet_server.py --binary <parakeet-server> --model <.gguf> --port 8734
"""

import argparse
import array
import io
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
import wave
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SAMPLE_RATE = 16000
FRAME = SAMPLE_RATE * 30 // 1000  # 30 ms
MAX_COMPRESSION_RATIO = 2.4  # text that compresses this well is a loop


def decode_wav(data: bytes) -> array.array:
    """Mono 16-bit samples from a 16 kHz, 16-bit PCM WAV."""
    try:
        with wave.open(io.BytesIO(data)) as wav:
            if wav.getsampwidth() != 2 or wav.getframerate() != SAMPLE_RATE:
                raise ValueError("expected 16-bit PCM at 16 kHz")
            channels = wav.getnchannels()
            frames = wav.readframes(wav.getnframes())
    except (wave.Error, EOFError) as exc:
        raise ValueError(f"not a WAV file: {exc}") from exc
    samples = array.array("h", frames)
    if sys.byteorder == "big":
        samples.byteswap()
    if channels > 1:
        samples = array.array(
            "h", (sum(samples[i : i + channels]) // channels for i in range(0, len(samples), channels))
        )
    return samples


def mono_wav(samples: array.array) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(samples.tobytes())
    return buffer.getvalue()


def level_db(samples: array.array) -> float:
    """Loudness of the 30 ms frames, in dBFS: the level only a tenth of them exceed."""
    count = len(samples) // FRAME
    if not count:
        return -120.0
    rms = sorted(
        math.sqrt(sum((s / 32768.0) ** 2 for s in samples[i * FRAME : (i + 1) * FRAME]) / FRAME)
        for i in range(count)
    )
    position = 0.9 * (count - 1)  # numpy.percentile's default (linear) interpolation
    low = int(position)
    high = min(low + 1, count - 1)
    value = rms[low] + (rms[high] - rms[low]) * (position - low)
    return max(-120.0, 20 * math.log10(value + 1e-12))


def looping(text: str) -> bool:
    data = text.encode()
    return len(data) > 0 and len(data) / len(zlib.compress(data)) > MAX_COMPRESSION_RATIO


def multipart(fields: dict[str, str], wav: bytes) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    parts = [
        f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
        for name, value in fields.items()
    ]
    parts.append(
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="prompt.wav"\r\n'
        "Content-Type: audio/wav\r\n\r\n".encode()
        + wav
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def start_backend(binary: str, model: str, port: int, threads: int, device: str) -> subprocess.Popen:
    command = [
        binary,
        "--model",
        model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--threads",
        str(threads),
    ]
    # setpriv makes the kernel kill parakeet-server when this process dies, however it dies.
    guard = ["setpriv", "--pdeathsig", "KILL", "--"] if shutil.which("setpriv") else []
    # parakeet.cpp reads PARAKEET_DEVICE as a device name ("cpu", "CUDA0"); unset, it takes the first GPU.
    # The script's PARAKEET_DEVICE (cuda or cpu) arrives as --device, so it is never passed on as is.
    env = {k: v for k, v in os.environ.items() if k != "PARAKEET_DEVICE"}
    if device == "cpu":
        env["PARAKEET_DEVICE"] = "cpu"
    return subprocess.Popen([*guard, *command], env=env)


def wait_ready(backend: subprocess.Popen, url: str, seconds: float = 120) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if backend.poll() is not None:
            raise SystemExit(f"parakeet-server exited with {backend.returncode}")
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=2) as reply:
                if json.load(reply).get("status") == "ok":
                    return
        except (OSError, ValueError):
            pass
        time.sleep(0.5)
    raise SystemExit("parakeet-server did not become ready")


def make_handler(backend_url: str, model_name: str, min_level_db: float):
    lock = threading.Lock()  # one utterance at a time; the GPU is shared

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def reply(self, status: int, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                self.reply(200, {"status": "ok", "model": model_name, "prompt": ""})
            else:
                self.reply(404, {"detail": "Not Found"})

        def do_POST(self):
            if self.path != "/v1/transcribe":
                self.reply(404, {"detail": "Not Found"})
                return
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            try:
                samples = decode_wav(body)
            except ValueError as exc:
                self.reply(422, {"detail": str(exc)})
                return
            seconds, level = len(samples) / SAMPLE_RATE, level_db(samples)
            if level < min_level_db:
                self.reply(200, {"model": model_name, "text": "", "seconds": seconds, "level_db": level})
                return
            data, content_type = multipart({"response_format": "json"}, mono_wav(samples))
            request = urllib.request.Request(
                f"{backend_url}/v1/audio/transcriptions", data, {"Content-Type": content_type}
            )
            try:
                with lock:
                    started = time.perf_counter()
                    with urllib.request.urlopen(request, timeout=60) as reply:
                        result = json.load(reply)
                    ms = round(1000 * (time.perf_counter() - started))
            except (OSError, ValueError) as exc:
                self.reply(502, {"detail": f"parakeet-server failed: {exc}"})
                return
            text = str(result.get("text", "")).strip()
            hallucination = looping(text)
            self.reply(
                200,
                {
                    "model": model_name,
                    "text": "" if hallucination else text,
                    "seconds": seconds,
                    "level_db": level,
                    "ms": ms,
                    "hallucination": hallucination,
                },
            )

    return Handler


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", required=True, help="parakeet.cpp's parakeet-server")
    parser.add_argument("--model", required=True, help="a parakeet.cpp .gguf")
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8734)
    parser.add_argument("--backend-port", type=int, default=8750)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--min-level-db", type=float, default=-38.0)
    args = parser.parse_args()

    cpu = ", CPU" if args.device == "cpu" else ""
    name = args.model_name or f"parakeet-{Path(args.model).stem} (parakeet.cpp{cpu})"
    backend_url = f"http://127.0.0.1:{args.backend_port}"
    backend = start_backend(args.binary, args.model, args.backend_port, args.threads, args.device)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    try:
        wait_ready(backend, backend_url)
        server = ThreadingHTTPServer(
            (args.host, args.port), make_handler(backend_url, name, args.min_level_db)
        )
        print(f"Serving {name} at http://{args.host}:{args.port}", flush=True)
        server.serve_forever()
    finally:
        backend.terminate()
        try:
            backend.wait(10)
        except subprocess.TimeoutExpired:
            backend.kill()

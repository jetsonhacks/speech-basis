"""Where the speech models are, whether their servers answer, and how to start them.

Parakeet (speech to text) and Phonon (text to speech) run as separate programs, and the library talks to
them over HTTP. Silero VAD is a single file the library loads itself. The scripts in a checkout's `setups/`
directory set all three up and start the servers. Nothing here starts anything: a server that does not
answer is an error that says which command starts it.
"""

import os
from dataclasses import dataclass
from pathlib import Path

import httpx

START = "setups/local.sh start"
SETUP = "setups/local.sh setup"


@dataclass(frozen=True)
class Server:
    """A server: its name, as people know it, the base URL it answers at, and the command that starts it."""

    name: str
    url: str
    start: str = START


PARAKEET = Server("Parakeet", "http://127.0.0.1:8734")
PHONON = Server("Phonon", "http://127.0.0.1:8747")


class ServerUnavailable(ConnectionError):
    """A server did not answer, or answered that it is not well. The message says what to do."""


async def check(server: Server, client: httpx.AsyncClient | None = None, timeout: float = 2.0) -> dict:
    """Ask `server` for its health, and return what it says (its model, device and so on).

    Raises ServerUnavailable when nothing answers within `timeout` seconds or the answer is not a healthy
    one. Pass a `client` to reuse its connections; otherwise one is opened and closed here.
    """
    owned = client is None
    client = client or httpx.AsyncClient()
    try:
        reply = await client.get(f"{server.url}/health", timeout=timeout)
    except httpx.HTTPError as error:
        raise ServerUnavailable(
            f"{server.name} is not running at {server.url}. Start it with: {server.start}"
        ) from error
    finally:
        if owned:
            await client.aclose()
    if reply.status_code != 200:
        raise ServerUnavailable(f"{server.name} at {server.url} answered {reply.status_code}.")
    try:
        health = reply.json()
    except ValueError as error:
        raise ServerUnavailable(f"{server.name} at {server.url} did not answer with its health.") from error
    if not isinstance(health, dict) or health.get("status") != "ok":
        raise ServerUnavailable(f"{server.name} at {server.url} is running but not ready.")
    return health


def models_dir() -> Path:
    """Where the setup scripts put weights, builds and logs: $SPEECH_BASIS_MODELS_DIR, else
    ~/.cache/speech-basis."""
    configured = os.environ.get("SPEECH_BASIS_MODELS_DIR")
    return Path(configured) if configured else Path.home() / ".cache" / "speech-basis"


def silero_model() -> Path:
    """The Silero VAD model file. Raises FileNotFoundError, naming the setup command, if it is missing."""
    path = models_dir() / "silero-vad" / "model" / "silero_vad.onnx"
    if not path.is_file():
        raise FileNotFoundError(f"Silero VAD is not set up at {path}. Set it up with: {SETUP}")
    return path


PHONON_MODEL = "phonon-31m-en"  # the speech model setups/phonon.sh installs and starts (it names it too)


def phonon_catalog() -> Path:
    """Phonon's voice catalog, as setups/phonon.sh installs it beside the model: a directory holding
    ``voices.jsonl`` and the voices it lists. Raises FileNotFoundError, naming the setup command, if it is
    missing."""
    path = models_dir() / "phonon" / "catalog"
    if not (path / "voices.jsonl").is_file():
        raise FileNotFoundError(f"Phonon's voices are not set up at {path}. Set them up with: {SETUP}")
    return path

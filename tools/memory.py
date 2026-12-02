"""Measure the memory hearing and speaking take on this machine: the speech servers and a program using them.

    uv run python -m tools.memory [--rounds 2]

It runs examples/repeat.py, the whole loop, on a virtual microphone and speaker, and plays Phonon's speech
into the microphone, so it needs no person, no devices and no quiet room. Memory in use is the machine's
total less what is available (``/proc/meminfo``): on a Jetson the CPU and GPU share one memory, so this
counts the GPU's part too, which a process's own count leaves out.

What it does to the machine, in order, all undone at the end:
  1. makes a few spoken lines with Phonon (the servers must be running), into a temporary folder;
  2. stops Parakeet and Phonon (setups/local.sh's servers only) and measures the memory in use without them;
  3. adds a virtual microphone and speaker to PipeWire (a loopback and a null sink; the defaults stay);
  4. starts the servers again, then repeat.py on the virtual devices, and plays the lines in;
  5. removes the virtual devices and stops repeat.py. The servers are left running.

Other programs' memory moves the baseline a little: the report gives its range.
"""

import argparse
import asyncio
import os
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import wave
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import httpx
import numpy as np

from speech_basis.servers import PARAKEET, PHONON
from speech_basis.speaking.tts import PhononTTS

from .played_in import spoken_16k

LINES = (
    "What time is it?",
    "Um, I would like to hear the weather for tomorrow, please.",
    "The quick brown fox jumps over the lazy dog, and then it runs into the woods.",
    "Tell me about the moon.",
)
MIC_IN, MIC, SPEAKER = "speech_basis_memory_mic_in", "speech_basis_memory_mic", "speech_basis_memory_speaker"
RATE = 16000
NOISE_LEVEL = 30  # in 16-bit samples, about -60 dBFS: a quiet room, so the microphone is never exact zeros
REPLY_SECONDS = 6.0  # a line's reply, said back, fits in this
START_SECONDS = 15.0  # repeat.py: echo cancellation, Silero, the first connections


def in_use_mb() -> float:
    """The memory in use, in MB: MemTotal less MemAvailable."""
    info = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    return (int(info["MemTotal"].split()[0]) - int(info["MemAvailable"].split()[0])) / 1024


def sampled(seconds: float) -> list[float]:
    samples = []
    for _ in range(int(seconds * 2)):
        samples.append(in_use_mb())
        time.sleep(0.5)
    return samples


def resident_mb(pids: list[str]) -> float:
    """What these processes report as their own (resident) memory, in MB."""
    total = 0.0
    for pid in pids:
        try:
            status = Path(f"/proc/{pid}/status").read_text()
        except FileNotFoundError:
            continue
        total += next((int(line.split()[1]) for line in status.splitlines() if line.startswith("VmRSS:")), 0)
    return total / 1024


def pids(pattern: str, exact: bool = False) -> list[str]:
    return subprocess.run(
        ["pgrep", "-x" if exact else "-f", pattern], capture_output=True, text=True
    ).stdout.split()


def write_wav(path: Path, pcm: bytes) -> Path:
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(RATE)
        out.writeframes(pcm)
    return path


async def spoken_lines(folder: Path) -> list[Path]:
    """Each line as Phonon says it, at 16 kHz, with a second of quiet after it."""
    async with PhononTTS() as tts:
        return [
            write_wav(folder / f"line{i}.wav", await spoken_16k(tts, text) + bytes(2 * RATE))
            for i, text in enumerate(LINES)
        ]


def answering(url: str) -> bool:
    try:
        return httpx.get(f"{url}/health", timeout=2).status_code == 200
    except httpx.HTTPError:
        return False


def servers(action: str) -> None:
    for name in ("parakeet", "phonon"):
        subprocess.run(["bash", f"setups/{name}.sh", action], capture_output=True)


@contextmanager
def virtual_devices(noise: Path) -> Iterator[None]:
    """A virtual microphone (fed through MIC_IN, faint noise playing into it) and a virtual speaker."""
    module = subprocess.run(
        ["pactl", "load-module", "module-null-sink", f"sink_name={SPEAKER}", "channels=1"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()  # fmt: skip
    loopback = subprocess.Popen(
        [
            "pw-loopback", "--channels", "1",
            f"--capture-props=media.class=Audio/Sink node.name={MIC_IN}",
            f"--playback-props=media.class=Audio/Source node.name={MIC}",
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )  # fmt: skip
    time.sleep(2)
    room = subprocess.Popen(["pw-play", "--target", MIC_IN, str(noise)], stderr=subprocess.DEVNULL)
    try:
        yield
    finally:
        for process in (room, loopback):
            process.terminate()
            process.wait(5)
        subprocess.run(["pactl", "unload-module", module], capture_output=True)


def report(name: str, samples: list[float], baseline: float) -> None:
    middle = statistics.median(samples)
    print(f"{name:34} {middle - baseline:+6.0f} MB  (in use {middle:.0f} MB)")


def measure(rounds: int, folder: Path) -> None:
    lines = asyncio.run(spoken_lines(folder))
    seconds = START_SECONDS + rounds * len(lines) * (REPLY_SECONDS + 4) + 60
    noise = np.random.default_rng(0).integers(-NOISE_LEVEL, NOISE_LEVEL, int(seconds * RATE), dtype=np.int16)
    room = write_wav(folder / "room.wav", noise.astype("<i2").tobytes())

    servers("stop")
    time.sleep(5)
    if answering(PARAKEET.url) or answering(PHONON.url):
        servers("start")
        sys.exit(
            "A speech server still answers after setups/local.sh stopped its own: it was started some other "
            "way, so there is no baseline without it. Stop it and run this again."
        )
    without = sampled(10)
    baseline = statistics.median(without)
    spread = f"range {min(without):.0f}-{max(without):.0f}"
    print(f"{'baseline, no speech servers':34} {baseline:6.0f} MB  ({spread})")

    peak, done = [0.0], threading.Event()

    def watch() -> None:
        while not done.is_set():
            peak[0] = max(peak[0], in_use_mb())
            time.sleep(0.2)

    with virtual_devices(room):
        subprocess.run(["bash", "setups/local.sh", "start"], capture_output=True)
        report("speech servers, idle", sampled(10), baseline)
        before = set(pids("pw-cli", exact=True))
        log = (folder / "repeat.log").open("w")
        repeat = subprocess.Popen(
            ["uv", "run", "examples/repeat.py", "--microphone", MIC, "--speaker", SPEAKER],
            stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "NO_COLOR": "1"},
        )  # fmt: skip
        parts: dict[str, float] = {}
        try:
            time.sleep(START_SECONDS)
            threading.Thread(target=watch, daemon=True).start()
            for line in lines * rounds:
                subprocess.run(["pw-play", "--target", MIC_IN, str(line)])
                time.sleep(REPLY_SECONDS)
            report(f"with repeat.py, after {len(lines) * rounds} lines", sampled(5), baseline)
            print(f"{'peak':34} {peak[0] - baseline:+6.0f} MB")
            parts = {
                "repeat.py (Silero, ONNX Runtime)": resident_mb(pids("examples/repeat.py")),
                "echo canceller (pw-cli)": resident_mb(
                    [p for p in pids("pw-cli", exact=True) if p not in before]
                ),
                "Parakeet and its front end": resident_mb(pids("parakeet")),
                "Phonon": resident_mb(pids("phonon_server.py")),
            }
        finally:
            done.set()
            repeat.terminate()
            repeat.wait(10)
            log.close()
    print("\nWhat each process reports as its own (its GPU memory is not in these):")
    for name, mb in parts.items():
        print(f"  {name:34} {mb:5.0f} MB")
    said = (folder / "repeat.log").read_text().count("  said ")
    print(f"\nrepeat.py said back {said} of {len(lines) * rounds} lines.")
    if said < len(lines) * rounds:
        print((folder / "repeat.log").read_text()[-2000:])


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--rounds", type=int, default=2, help="times through the lines (default 2)")
    rounds = parser.parse_args().rounds
    if not (answering(PARAKEET.url) and answering(PHONON.url)):
        sys.exit("Start the speech servers first: setups/local.sh start")
    with tempfile.TemporaryDirectory() as folder:
        measure(rounds, Path(folder))


if __name__ == "__main__":
    main()

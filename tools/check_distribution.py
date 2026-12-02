"""Build the wheel and source distribution, check what is in them, and install the wheel afresh.

    uv run python -m tools.check_distribution [--forbidden WORDS_FILE]

The wheel must hold the package and its metadata only; the source distribution, the package with its
examples, setups, tests, tools and documents. Neither may hold models, recordings, binaries, large files or
secrets. ``--forbidden`` names a file kept outside the repository, one word or phrase a line, none of which
may appear in either archive (names that must not ship, say). Then the wheel is installed into
a new environment outside the checkout: with no extras, every module must import without loading ONNX Runtime
or normt2s; with ``[english]``, a sentence must normalize.
"""

import argparse
import re
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

from tools.check_secrets import check as check_secrets

ROOT = Path(__file__).resolve().parents[1]
MAX_FILE_BYTES = 2 * 1024 * 1024
SDIST_HOMES = {"src", "tests", "tools", "examples", "setups", "docs", ".githooks"}
SDIST_FILES = {"pyproject.toml", "uv.lock", "README.md", "LICENSE", "AGENTS.md", "PKG-INFO", ".gitignore"}
BINARY = {".onnx", ".gguf", ".safetensors", ".bin", ".so", ".wav", ".mp3", ".flac", ".pcm", ".npy", ".npz"}
MODULES = [
    "speech_basis",
    "speech_basis.servers",
    "speech_basis.pipewire",
    "speech_basis.audio",
    "speech_basis.echo_cancel",
    "speech_basis.hearing.hearing",
    "speech_basis.hearing.vad",
    "speech_basis.hearing.health",
    "speech_basis.speaking.speaking",
    "speech_basis.speaking.tts",
]


def build(into: Path) -> tuple[Path, Path]:
    subprocess.run(["uv", "build", "--out-dir", str(into)], cwd=ROOT, check=True, capture_output=True)
    return next(into.glob("*.whl")), next(into.glob("*.tar.gz"))


def wheel_files(path: Path) -> dict[str, bytes]:
    with zipfile.ZipFile(path) as archive:
        return {name: archive.read(name) for name in archive.namelist() if not name.endswith("/")}


def sdist_files(path: Path) -> dict[str, bytes]:
    with tarfile.open(path) as archive:
        files = {}
        for member in archive.getmembers():
            content = archive.extractfile(member) if member.isfile() else None
            if content is not None:
                name = PurePosixPath(member.name)
                files[name.relative_to(name.parts[0]).as_posix()] = content.read()
        return files


def problems(kind: str, files: dict[str, bytes], forbidden: list[str]) -> list[str]:
    found = []
    for name, data in files.items():
        if PurePosixPath(name).suffix.lower() in BINARY:
            found.append(f"{kind}: {name}: a model, recording or binary file")
        if len(data) > MAX_FILE_BYTES:
            found.append(f"{kind}: {name}: larger than {MAX_FILE_BYTES // 1024 // 1024} MiB")
        text = data.decode("utf-8", errors="replace")
        for word in forbidden:  # whole words only: a word is not found inside a longer one
            pattern = re.compile(rf"(?<![\w]){re.escape(word)}(?![\w])", re.IGNORECASE)
            if pattern.search(text) or pattern.search(name):
                found.append(f"{kind}: {name}: contains a forbidden word")
    found += [f"{kind}: {failure}" for failure in check_secrets(files)]
    return found


def layout(wheel: dict[str, bytes], sdist: dict[str, bytes]) -> list[str]:
    found = [
        f"wheel: {name}: outside the package"
        for name in wheel
        if not name.startswith(("speech_basis/", "speech_basis-"))
    ]
    if "speech_basis/py.typed" not in wheel:
        found.append("wheel: py.typed is missing")
    if not any(name.endswith("licenses/LICENSE") for name in wheel):
        found.append("wheel: the license is missing")
    for name in sdist:
        top = PurePosixPath(name).parts[0]
        if top not in SDIST_HOMES and name not in SDIST_FILES:
            found.append(f"sdist: {name}: not part of the source distribution")
    return found


def fresh_install(wheel: Path, folder: Path) -> list[str]:
    """Install the wheel into new environments outside the checkout, and use it."""
    found = []
    imports = "; ".join(f"import {module}" for module in MODULES)
    core = f"import sys; {imports}; print(sorted(m for m in ('onnxruntime', 'normt2s') if m in sys.modules))"
    english = "from speech_basis.speaking.normalize import phonon; print(phonon()('It costs $3.50.'))"
    for name, extra, script, expected in (
        ("core", "", core, "[]"),
        ("english", "[english]", english, "It costs three dollars and fifty cents."),
    ):
        venv = folder / name
        subprocess.run(["uv", "venv", "-q", "--python", "3.12", str(venv)], check=True, cwd=folder)
        python = str(venv / "bin" / "python")
        subprocess.run(
            ["uv", "pip", "install", "-q", "--python", python, f"{wheel}{extra}"], check=True, cwd=folder
        )
        result = subprocess.run([python, "-I", "-c", script], capture_output=True, text=True, cwd=folder)
        if result.returncode or result.stdout.strip() != expected:
            found.append(f"install {name}: {result.stdout.strip() or result.stderr.strip()[-300:]}")
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "--forbidden", type=Path, help="a file outside the repository: words that must not appear"
    )
    args = parser.parse_args()
    forbidden = (
        [line.strip() for line in args.forbidden.read_text().splitlines() if line.strip()]
        if args.forbidden
        else []
    )
    with tempfile.TemporaryDirectory(prefix="speech-basis-release-") as directory:
        folder = Path(directory)
        wheel_path, sdist_path = build(folder / "dist")
        wheel, sdist = wheel_files(wheel_path), sdist_files(sdist_path)
        found = (
            layout(wheel, sdist) + problems("wheel", wheel, forbidden) + problems("sdist", sdist, forbidden)
        )
        found += fresh_install(wheel_path, folder)
        print(f"{wheel_path.name}: {len(wheel)} files; {sdist_path.name}: {len(sdist)} files")
        print(f"checked for {len(forbidden)} forbidden word(s)")
    print("\n".join(found) if found else "The distribution is clean, and the wheel installs and runs afresh.")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())

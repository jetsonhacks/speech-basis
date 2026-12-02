"""The package imports on its own, and the checkout meets its own size rules."""

import subprocess
import sys
from pathlib import Path

from tools.check_structure import check

ROOT = Path(__file__).resolve().parents[1]


def test_package_imports_without_opening_anything():
    # A fresh interpreter, so nothing another test imported can hide a missing dependency.
    result = subprocess.run(
        [sys.executable, "-c", "import speech_basis, sys; print(speech_basis.__version__)"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip()


def test_core_modules_import_without_the_extras():
    # The development environment has normt2s, so this checks that nothing in the core reaches for it.
    core = (
        "speech_basis, speech_basis.servers, speech_basis.pipewire, speech_basis.hearing.hearing, "
        "speech_basis.hearing.vad, speech_basis.speaking.speaking, speech_basis.speaking.tts, "
        "speech_basis.echo_cancel"
    )
    script = f"import sys, {core}; print(sorted(m for m in ('normt2s', 'onnxruntime') if m in sys.modules))"
    result = subprocess.run([sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


def test_checkout_meets_size_limits():
    tracked = subprocess.run(
        ["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True
    ).stdout.split(b"\0")
    files = {}
    for raw in tracked:
        path = raw.decode()
        if path and (ROOT / path).is_file():
            files[path] = (ROOT / path).read_bytes()
    assert check(files) == []

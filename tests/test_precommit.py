"""Exercise the real hook driver against disposable Git indexes."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def stage(root, path, text):
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text)
    subprocess.run(["git", "add", path], cwd=root, check=True, capture_output=True)


@pytest.fixture
def checkout(tmp_path):
    subprocess.run(["git", "init", "--quiet"], cwd=tmp_path, check=True)
    stage(tmp_path, "pyproject.toml", "[tool.ruff]\nline-length = 110\n")
    stage(tmp_path, "uv.lock", "version = 1\n")
    return tmp_path


def run_hook(root):
    return subprocess.run(
        [sys.executable, str(ROOT / "tools/precommit.py")], cwd=root, capture_output=True, text=True
    )


def test_hook_accepts_valid_index_without_changing_files(checkout):
    stage(checkout, "example.py", "answer = 42\n")
    before = (checkout / "example.py").read_bytes()
    result = run_hook(checkout)
    assert result.returncode == 0, result.stderr
    assert (checkout / "example.py").read_bytes() == before


def test_documentation_commit_before_package_shell_still_checks_secrets(tmp_path):
    subprocess.run(["git", "init", "--quiet"], cwd=tmp_path, check=True)
    stage(tmp_path, "README.md", "# Project plan\n")
    assert run_hook(tmp_path).returncode == 0
    stage(tmp_path, ".env", "")
    assert "credential-file" in run_hook(tmp_path).stderr


def test_python_index_requires_package_configuration(tmp_path):
    subprocess.run(["git", "init", "--quiet"], cwd=tmp_path, check=True)
    stage(tmp_path, "example.py", "answer = 42\n")
    result = run_hook(tmp_path)
    assert result.returncode != 0
    assert "Stage pyproject.toml and uv.lock" in result.stderr


def test_hook_rejects_staged_format_error_hidden_by_unstaged_fix(checkout):
    stage(checkout, "example.py", "answer=42\n")
    (checkout / "example.py").write_text("answer = 42\n")
    result = run_hook(checkout)
    assert result.returncode != 0
    assert "reformatted" in result.stdout + result.stderr
    assert (checkout / "example.py").read_text() == "answer = 42\n"


@pytest.mark.parametrize(
    "path,source,message",
    [
        ("bad.py", "print(unknown_name)\n", "F821"),
        ("large.py", "# comment\n" * 501, "physical lines"),
        ("long.py", "def long():\n" + "    pass\n" * 100, "physical lines"),
    ],
)
def test_hook_rejects_staged_lint_and_size(checkout, path, source, message):
    stage(checkout, path, source)
    result = run_hook(checkout)
    assert result.returncode != 0
    assert message in result.stdout + result.stderr


def test_hook_secret_failure_precedes_ruff_and_never_displays_credential(checkout):
    value = "gh" + "p_" + "a" * 36
    stage(checkout, "settings.py", 'credential = "' + value + '"\n')
    (checkout / "settings.py").write_text('credential = "placeholder"\n')
    result = run_hook(checkout)
    assert result.returncode != 0
    assert "settings.py:1: service-token" in result.stderr
    assert value not in result.stdout + result.stderr

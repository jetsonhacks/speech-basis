"""Secret diagnostics redact values and follow staged rather than working data."""

import subprocess

import pytest

from tools.check_secrets import check
from tools.git_index import staged_files


def git(root, *args):
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


@pytest.fixture
def repository(tmp_path):
    git(tmp_path, "init", "--quiet")
    return tmp_path


def test_staged_secret_detected_even_after_working_copy_is_redacted(repository):
    value = "AK" + "IA" + "A" * 16
    path = repository / "settings.py"
    path.write_text(f'credential = "{value}"\n')
    git(repository, "add", "settings.py")
    path.write_text('credential = "placeholder"\n')
    failures = check(staged_files(repository))
    assert failures == ["settings.py:1: aws-access-key"]
    assert value not in "\n".join(failures)


def test_unstaged_secret_is_not_mistaken_for_index_content(repository):
    path = repository / "settings.py"
    path.write_text('credential = "placeholder"\n')
    git(repository, "add", "settings.py")
    path.write_text('credential = "' + "AK" + "IA" + "A" * 16 + '"\n')
    assert check(staged_files(repository)) == []


def test_generic_assignment_and_template_secret_are_rejected_without_values():
    value = "very-private-" + "credential"
    name = "PASS" + "WORD"
    failures = check({".env.example": f'{name}="{value}"\n'.encode()})
    assert failures == [".env.example:1: credential-assignment"]
    assert value not in str(failures)
    assert check({".env.example": b'API_KEY="<your-key>"\n'}) == []
    assert check({".env": b""}) == [".env:1: credential-file"]


def test_credential_containers_and_private_key_headers():
    assert check({"credentials/local.json": b"{}"})
    header = "-----BEGIN " + "PRIVATE KEY-----"
    assert check({"notes.txt": header.encode()}) == ["notes.txt:1: private-key"]


def test_unquoted_configuration_secret_and_authenticated_url():
    name = "PASS" + "WORD"
    assert check({".env.example": f"{name}=private-value\n".encode()})
    address = "postgres://" + "reader:private-value@host/db"
    failures = check({"settings.txt": address.encode()})
    assert failures == ["settings.txt:1: credential-url"]
    assert "private-value" not in str(failures)

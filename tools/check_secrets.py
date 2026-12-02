"""Conservative staged-content rules; diagnostics never contain matched values.

Patterns are a guardrail, not proof that arbitrary private information is absent.
Keep credentials and recordings outside the checkout even when ignored.
"""

import re
from pathlib import PurePosixPath

RULES = {
    "private-key": re.compile(r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----"),
    "aws-access-key": re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    "service-token": re.compile(
        r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}"
        r"|hf_[A-Za-z0-9]{25,}|xox[baprs]-[A-Za-z0-9-]{20,}"
        r"|sk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{20,}|AIza[A-Za-z0-9_-]{30,})\b"
    ),
    "credential-url": re.compile(r"[a-zA-Z][a-zA-Z0-9+.-]*://[^\s/:@]+:[^\s/@]+@"),
}
ASSIGNMENT = re.compile(
    r"(?i)[\"']?\b(?:api[_-]?key|access[_-]?token|auth[_-]?token|password|passwd|"
    r"client[_-]?secret|secret[_-]?key|api[_-]?token|secret)[\"']?\s*[:=]\s*[\"']([^\"'\r\n]+)[\"']"
)
BARE_CONFIG = re.compile(
    r"(?i)^\s*(?:export\s+)?(?:api[_-]?key|access[_-]?token|password|passwd|client[_-]?secret)"
    r"\s*[:=]\s*([^\s#\"']+)"
)
PLACEHOLDERS = {"", "example", "placeholder", "changeme", "your-key", "your-token", "test", "dummy"}


def sensitive_path(path: str) -> bool:
    """Reject credential containers even if their current contents look harmless."""
    parts = PurePosixPath(path.lower()).parts
    name = parts[-1]
    template = name.endswith((".example", ".sample", ".template"))
    return (
        any(
            part in {".aws", ".ssh", ".gnupg", "secrets", ".secrets", "credentials", ".credentials"}
            for part in parts
        )
        or name in {".netrc", ".pypirc", "id_rsa", "id_ed25519"}
        or name.endswith((".pem", ".key", ".p12", ".pfx", ".keystore"))
        or name.startswith(
            ("id_rsa", "id_ed25519", "credentials.", "client_secret", "service-account", "service_account")
        )
        or (not template and (name == ".env" or name.startswith(".env.") or name.endswith(".env")))
    )


def check(files: dict[str, bytes]) -> list[str]:
    """Inspect supplied snapshots; return only path, line and rule diagnostics."""
    failures = []
    for path, data in sorted(files.items()):
        if sensitive_path(path):
            failures.append(f"{path}:1: credential-file")
        for number, line in enumerate(data.decode("utf-8", errors="replace").splitlines(), 1):
            for rule, pattern in RULES.items():
                if pattern.search(line):
                    failures.append(f"{path}:{number}: {rule}")
            matches = list(ASSIGNMENT.finditer(line))
            name = PurePosixPath(path).name
            if name.startswith(".env") or PurePosixPath(path).suffix in {
                ".env",
                ".toml",
                ".yaml",
                ".yml",
                ".ini",
                ".conf",
            }:
                matches.extend(BARE_CONFIG.finditer(line))
            for match in matches:
                value = match.group(1).strip()
                if value.lower() not in PLACEHOLDERS and not value.startswith(("${", "<")):
                    failures.append(f"{path}:{number}: credential-assignment")
    return failures

"""Model tests run against the real servers, started with the setup scripts.

`uv run pytest -m models` starts any server that is not already running and leaves them running, so the
next run starts at once; `setups/local.sh stop` stops them. A server that cannot start fails the run with
the script's own explanation: it is never skipped quietly.
"""

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="session", autouse=True)
def servers():
    started = subprocess.run(
        ["bash", str(ROOT / "setups" / "local.sh"), "start"], capture_output=True, text=True, timeout=300
    )
    if started.returncode != 0:
        pytest.fail(f"The speech servers did not start:\n{started.stdout}{started.stderr}", pytrace=False)

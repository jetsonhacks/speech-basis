"""Check immutable staged content; never repair or stage files automatically."""

import subprocess
import sys
import tempfile
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools import check_secrets, check_structure
from tools.git_index import staged_files


def main() -> int:
    """Fail clearly on staged secrets, size violations or Ruff findings."""
    root = Path.cwd()
    try:
        files = staged_files(root)
        for checker in (check_secrets, check_structure):
            failures = checker.check(files)
            if failures:
                print("\n".join(failures), file=sys.stderr)
                return 1
        if not {"pyproject.toml", "uv.lock"} <= files.keys():
            if not any(path.endswith(".py") for path in files):
                print("Staged documentation checks passed; no Python package in this index yet.")
                return 0
            print("Stage pyproject.toml and uv.lock before running package checks.", file=sys.stderr)
            return 1
        with tempfile.TemporaryDirectory(prefix="speech-basis-index-") as directory:
            snapshot = Path(directory)
            for path, data in files.items():
                target = snapshot / path
                if not target.resolve().is_relative_to(snapshot):
                    raise ValueError("Unsafe index path")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
            for args in (["check", "--no-cache", "."], ["format", "--check", "--no-cache", "."]):
                result = subprocess.run([sys.executable, "-m", "ruff", *args], cwd=snapshot, check=False)
                if result.returncode:
                    return result.returncode
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        # Subprocess diagnostics must not include captured blob contents.
        print(f"Staged checks could not complete: {error}", file=sys.stderr)
        return 1
    print("Staged secret, size and Ruff checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

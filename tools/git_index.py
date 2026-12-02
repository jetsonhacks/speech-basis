"""Read immutable staged blobs, including files changed only in the index."""

import subprocess
from pathlib import Path


def staged_files(root: Path) -> dict[str, bytes]:
    """Return tracked index content; reject conflicts, symlinks and large blobs."""
    listing = subprocess.run(
        ["git", "ls-files", "--stage", "-z"], cwd=root, check=True, capture_output=True
    ).stdout
    files = {}
    for entry in listing.split(b"\0"):
        if not entry:
            continue
        metadata, raw_path = entry.split(b"\t", 1)
        mode, oid, stage = metadata.decode("ascii").split()
        path = raw_path.decode("utf-8")
        if stage != "0" or mode not in {"100644", "100755"}:
            raise ValueError(f"{path}: resolve conflicts or unsupported index entry before committing")
        size = subprocess.run(
            ["git", "cat-file", "-s", oid], cwd=root, check=True, capture_output=True, text=True
        )
        if int(size.stdout) > 2 * 1024 * 1024:
            raise ValueError(f"{path}: blob exceeds 2 MiB review limit")
        files[path] = subprocess.run(
            ["git", "cat-file", "blob", oid], cwd=root, check=True, capture_output=True
        ).stdout
    return files

"""This computer, through NVIDIA's jetson-device-skills: read-only, and only what a spoken answer needs.

An Agent Skill is instructions plus files, not a function, so each tool here does what its SKILL.md says
to do, and returns a trimmed part of what that reported (the scripts' whole output would be about a thousand
tokens of prompt):

- ``device``: jetson-print-device-info has no script; its steps are followed here: the device-tree model,
  ``/etc/nv_tegra_release``, ``nvpmodel -q``, the kernel, uptime and OS.
- ``health``: jetson-diagnostic's ``scripts/snapshot.sh``.
- ``memory``: jetson-memory-audit's ``scripts/audit.sh`` (never its ``drop_caches.sh``).

The skills are found where they are installed: ``JETSON_SKILLS_DIR`` if set, else Claude Code's skills
folder, else a ``jetson-device-skills`` checkout in the home folder. Every command is a fixed argument list
with a timeout; nothing the person said or the model chose becomes part of one. A script still running when
the reply is cancelled (the person talked over it) is killed.

These return the facts for the model to word, not a sentence.
"""

import asyncio
import json
import os
import platform
import re
from pathlib import Path
from typing import Any, TypeGuard

SKILLS_ENV = "JETSON_SKILLS_DIR"
TEGRA_SECONDS = "1"  # tegrastats' sample length; the scripts' default is 3
NOT_JETSON_EXIT = 2  # the scripts' exit status off a Jetson
MODEL_PATH = Path("/proc/device-tree/model")
RELEASE_PATH = Path("/etc/nv_tegra_release")
OS_RELEASE_PATH = Path("/etc/os-release")
_RELEASE = re.compile(r"#\s*R(\d+)\s*\(release\),\s*REVISION:\s*([\d.]+)")
_KB_PER_MB, _KB_PER_GB = 1024, 1024 * 1024


class _Unavailable(Exception):
    """The skill, its script, or the Jetson it reads is not here; the message is for the model."""


def _skill(name: str) -> Path:
    """The installed skill ``name``."""
    roots = [Path(os.environ[SKILLS_ENV]).expanduser()] if os.environ.get(SKILLS_ENV) else []
    roots += [Path.home() / ".claude" / "skills", Path.home() / "jetson-device-skills" / "skills"]
    for root in roots:
        if (root / name / "SKILL.md").is_file():
            return (root / name).resolve()
    raise _Unavailable(f"the {name} skill is not installed")


async def _run(argv: list[str]) -> tuple[int, str]:
    """A fixed command's exit status and output; killed if the caller is cancelled or gives up."""
    try:
        process = await asyncio.create_subprocess_exec(
            *argv, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL
        )
    except OSError:
        return 127, ""
    try:
        out, _ = await process.communicate()
    except BaseException:
        process.kill()
        await process.wait()
        raise
    return process.returncode or 0, out.decode(errors="replace")


async def _script(skill: str, script: str, *args: str) -> dict[str, Any]:
    path = _skill(skill) / "scripts" / script
    if not path.is_file():
        raise _Unavailable(f"the {skill} skill has no {script}")
    status, out = await _run(["bash", str(path), *args])
    if status == NOT_JETSON_EXIT:
        raise _Unavailable("this computer is not a Jetson, or cannot see its Jetson hardware")
    try:
        result = json.loads(out) if status == 0 else None
    except ValueError:
        result = None
    if not isinstance(result, dict):
        raise _Unavailable(f"{script} failed")
    return result


async def device() -> dict[str, Any]:
    """The Jetson's model, L4T release, OS, power mode, kernel and uptime."""
    try:
        _skill("jetson-print-device-info")  # its SKILL.md is the authority for these steps
        return await device_facts()
    except _Unavailable as error:
        return {"error": str(error)}


async def device_facts() -> dict[str, Any]:
    try:
        model = MODEL_PATH.read_bytes().replace(b"\0", b"").decode(errors="replace").strip()
    except OSError:
        model = ""
    if "Jetson" not in model:
        raise _Unavailable("this computer is not a Jetson, or cannot see its Jetson hardware")
    try:
        release = _RELEASE.search(RELEASE_PATH.read_text(errors="replace").splitlines()[0])
    except (OSError, IndexError):
        release = None
    power = (await _run(["nvpmodel", "-q"]))[1].splitlines()
    uptime = (await _run(["uptime", "-p"]))[1].removeprefix("up ").strip()
    return {
        "model": model,
        "l4t_release": f"{release.group(1)}.{release.group(2)}" if release else None,
        "os": _os_name(),
        "power_mode": power[0].split(":", 1)[-1].strip() if power else None,
        "kernel": platform.release(),
        "uptime": uptime or None,
    }


async def health() -> dict[str, Any]:
    """jetson-diagnostic's snapshot: temperatures, memory, power mode, main disk, GPU memory by program."""
    try:
        snapshot = await _script(
            "jetson-diagnostic", "snapshot.sh", "--tegra-secs", TEGRA_SECONDS, "--top-procs", "5"
        )
    except _Unavailable as error:
        return {"error": str(error)}
    return health_from(snapshot)


def health_from(snapshot: dict[str, Any]) -> dict[str, Any]:
    thermal = {
        _zone(name): round(value) for name, value in (snapshot.get("thermal_c") or {}).items() if _real(value)
    }
    root = next((disk for disk in snapshot.get("disk") or () if disk.get("mount") == "/"), {})
    gpu = [
        {"program": row.get("cmd"), "gpu_memory_mb": row.get("used_mib")}
        for row in snapshot.get("gpu_processes") or ()
        if row.get("cmd") and _real(row.get("used_mib"))
    ]
    return {
        "model": snapshot.get("product_model"),
        "temperatures_c": thermal,
        **_memory(snapshot),
        "power_mode": (snapshot.get("power") or {}).get("nvpmodel_name"),
        "main_disk_used_percent": root.get("used_pct"),
        "gpu_memory_by_program": sorted(gpu, key=lambda row: -row["gpu_memory_mb"])[:3],
    }


async def memory() -> dict[str, Any]:
    """jetson-memory-audit's audit: memory free and cached, the programs using the most, the desktop."""
    try:
        audit = await _script("jetson-memory-audit", "audit.sh", "--tegra-secs", TEGRA_SECONDS)
    except _Unavailable as error:
        return {"error": str(error)}
    return memory_from(audit)


def memory_from(audit: dict[str, Any]) -> dict[str, Any]:
    kb = audit.get("memory_kb") or {}
    top = [
        {"program": row.get("cmd"), "memory_mb": round(row["pss_kb"] / _KB_PER_MB)}
        for row in audit.get("procrank_top") or ()
        if row.get("cmd") and _real(row.get("pss_kb"))
    ]
    gpu = [
        {"program": row.get("cmd"), "gpu_memory_mb": round(row["kb"] / _KB_PER_MB)}
        for row in (audit.get("nvmap") or {}).get("top_clients") or ()
        if row.get("cmd") and _real(row.get("kb"))
    ]
    return {
        **_memory(audit),
        "file_cache_gb": _gb(kb.get("cached")),
        "swap_gb": _gb(kb.get("swap_total")),
        "programs_using_most": top[:5],
        **({"gpu_memory_by_program": gpu[:3]} if gpu else {}),
        "desktop_at_boot": audit.get("default_systemd_target") == "graphical.target",
    }


def _memory(result: dict[str, Any]) -> dict[str, Any]:
    kb = result.get("memory_kb") or {}
    return {"memory_total_gb": _gb(kb.get("total")), "memory_available_gb": _gb(kb.get("available"))}


def _gb(kb: object) -> float | None:
    return round(kb / _KB_PER_GB, 1) if _real(kb) else None


def _zone(name: str) -> str:
    """ "gpu-thermal" is "gpu"; "tj-thermal" is the junction, the hottest point on the chip."""
    name = name.removesuffix("-thermal").removesuffix("_thermal")
    return "junction" if name.lower() == "tj" else name


def _os_name() -> str | None:
    try:
        lines = OS_RELEASE_PATH.read_text().splitlines()
    except OSError:
        return None
    for line in lines:
        if line.startswith("PRETTY_NAME="):
            return line.partition("=")[2].strip().strip('"') or None
    return None


def _real(value: object) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool)

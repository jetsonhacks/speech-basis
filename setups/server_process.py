"""Record and stop Linux server processes without trusting a reusable PID alone."""

import ctypes
import os
import select
import signal
import sys
from pathlib import Path

# Linux uapi numbers. The CPython `uv run` selects can be built without
# os.pidfd_open (no HAVE_SYS_PIDFD_H) even when the kernel has these calls.
_SYS_pidfd_send_signal = 424
_SYS_pidfd_open = 434


def start_time(pid: int) -> str:
    # The command name can contain spaces and parentheses; fields follow its last ')'.
    return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]


def _syscall(number: int, *args: int) -> int:
    libc = ctypes.CDLL(None, use_errno=True)
    syscall = libc.syscall
    syscall.restype = ctypes.c_long
    syscall.argtypes = (ctypes.c_long,) * (1 + len(args))
    result = syscall(number, *args)
    if result < 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    return int(result)


def _pidfd_open(pid: int) -> int:
    open_pidfd = getattr(os, "pidfd_open", None)
    if open_pidfd is not None:
        return open_pidfd(pid)
    return _syscall(_SYS_pidfd_open, pid, 0)


def _pidfd_send_signal(pidfd: int, sig: int) -> None:
    send = getattr(signal, "pidfd_send_signal", None)
    if send is not None:
        send(pidfd, sig)
        return
    _syscall(_SYS_pidfd_send_signal, pidfd, sig, 0, 0)


def stop(pid_file: Path, server: str) -> bool:
    handle = None
    stopped = False
    try:
        pid_text, recorded_start = pid_file.read_text().split()
        pid = int(pid_text)
        if pid <= 0:
            raise ValueError("invalid PID")
        handle = _pidfd_open(pid)
        arguments = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        # The server is the script an interpreter runs (argument 1) or a native program itself (argument 0).
        if start_time(pid) != recorded_start or os.fsencode(server) not in arguments[0:2]:
            raise ValueError("server identity changed")
        _pidfd_send_signal(handle, signal.SIGTERM)
        poller = select.poll()
        poller.register(handle, select.POLLIN)
        if not poller.poll(10_000):
            _pidfd_send_signal(handle, signal.SIGKILL)
        stopped = True
        return True
    except ValueError:
        print("No matching server process; keeping the stale PID file.")
        return False
    except OSError:
        print("Could not stop the server; keeping the PID file.")
        return False
    finally:
        if handle is not None:
            os.close(handle)
        if stopped:
            pid_file.unlink(missing_ok=True)


if __name__ == "__main__":
    command, filename, value = sys.argv[1:]
    pid_file = Path(filename)
    if command == "record":
        pid = int(value)
        pid_file.write_text(f"{pid} {start_time(pid)}\n")
    elif command == "stop":
        sys.exit(0 if stop(pid_file, value) else 1)
    else:
        raise ValueError(f"unknown command: {command}")

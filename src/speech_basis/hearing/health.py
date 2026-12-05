"""Is the microphone stream alive? A bounded watch over what hearing receives.

A microphone can fail without disconnecting: some USB devices keep delivering exact-zero samples. Real
silence never looks like that: over 23 hours of a microphone's audio logged by an earlier spoken application
(quiet rooms, its own speech under echo cancellation, every 30 ms frame), no frame was all zeros, the
quietest frames still peaked at 10 counts or more, and the longest run of exact zeros was 23 ms (as a stream
opens). Two seconds of nothing but zeros is far outside that. Yet a muted or zero-volume PipeWire source
delivers exact zeros too, so PipeWire is asked about mute before zeros are called a stall.

States (`MicHealth.check`), each with what it means and does:

* `OK`: samples arrive and are not all zero. Quiet rooms are OK.
* `MUTED`: zeros, and PipeWire says the source is muted or at zero volume: intentional, never reopened.
* `NO_DATA`: the stream has delivered nothing for `NO_DATA_SECONDS`.
* `SUSPECTED`: `ZERO_SECONDS` of exact zeros, not muted (or mute unknown): possibly a stalled device.
* `CONFIRMED`: zeros again within `CONFIRM_WITHIN_SECONDS` of reopening the stream: the device itself, not the
  stream. Reported, never repaired here.
* `MISSING`: the microphone, asked for by its card, is not connected. Hearing uses nothing else, looks for it
  again every `MISSING_RETRY_SECONDS`, and goes on with it when it is back (reported `OK`).

Recovery is one reopening of the stream per episode (`MAX_RESTARTS` in `RESTART_WINDOW_SECONDS` at most), and
only while nothing is being spoken and, for zeros, no utterance is being captured.
"""

import asyncio
import re
import shutil
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass

OK, MUTED, NO_DATA, SUSPECTED, CONFIRMED, MISSING = (
    "ok",
    "muted",
    "no data",
    "zeros: suspected stall",
    "zeros: stalled",
    "missing",
)
MISSING_RETRY_SECONDS = 2.0  # how often a missing microphone is looked for again
CHECK_SECONDS = 0.5  # how often a listening stream's health is judged
ZERO_SECONDS = 2.0
NO_DATA_SECONDS = 2.0
CONFIRM_WITHIN_SECONDS = 10.0
MAX_RESTARTS = 2
RESTART_WINDOW_SECONDS = 600.0
PACTL_TIMEOUT_SECONDS = 1.0


@dataclass(frozen=True)
class Verdict:
    state: str
    detail: str  # what was seen: durations, mute, reopenings
    restart: bool = False  # reopen the stream now


class MicHealth:
    """Watch one stream: `feed` every chunk, `check` on a timer, `restarted` after reopening."""

    def __init__(self, muted: Callable[[], bool | None], clock: Callable[[], float] = time.monotonic) -> None:
        self._muted = muted  # PipeWire's word on the source, asked only once zeros last
        self._clock = clock
        now = clock()
        self._last_data = now  # the stream's start counts as data: it gets `NO_DATA_SECONDS` to deliver
        self._zero_since: float | None = None
        self._mute: bool | None = None  # asked this episode
        self._asked = False
        self._restarted_at: float | None = None
        self._restarts: list[float] = []
        self._state, self._episode_start = OK, None
        self._confirmed = False  # this episode's zeros came back after a reopening: no more reopenings

    @property
    def state(self) -> str:
        return self._state

    @property
    def exhausted(self) -> bool:
        """No reopening is left: `MAX_RESTARTS` were made within the last `RESTART_WINDOW_SECONDS`."""
        return self._recent_restarts(self._clock()) >= MAX_RESTARTS

    def _recent_restarts(self, now: float) -> int:
        return sum(1 for at in self._restarts if now - at <= RESTART_WINDOW_SECONDS)

    def feed(self, pcm: bytes) -> None:
        now = self._clock()
        self._last_data = now
        if pcm and not any(pcm):
            if self._zero_since is None:
                self._zero_since = now
        elif pcm:
            self._zero_since = None
            self._asked = False

    def restarted(self) -> None:
        """The stream was reopened just now: it gets `NO_DATA_SECONDS` again, and zeros soon after confirm."""
        now = self._clock()
        self._restarted_at, self._last_data, self._zero_since, self._asked = now, now, None, False
        self._restarts.append(now)

    async def check(self, speaking: bool, capturing: bool) -> Verdict:
        """The state now, and whether to reopen the stream (never while ``speaking``, or ``capturing`` an
        utterance). PipeWire is asked about mute in a thread: ``pactl`` can take a second, and nothing else
        on the event loop (the speaker, above all) may wait for it."""
        now = self._clock()
        quiet_for = now - self._last_data
        zeros_for = now - self._zero_since if self._zero_since is not None else 0.0
        if quiet_for >= NO_DATA_SECONDS:
            return self._enter(NO_DATA, f"no samples for {quiet_for:.1f} s", now, speaking, capturing)
        if zeros_for < ZERO_SECONDS:
            if self._state != OK:
                episode = now - self._episode_start if self._episode_start is not None else 0.0
                detail = f"samples again after {episode:.1f} s ({len(self._restarts)} reopening(s) so far)"
                self._state, self._episode_start, self._confirmed = OK, None, False
                return Verdict(OK, detail)
            return Verdict(OK, "")
        if not self._asked:
            self._mute, self._asked = await asyncio.to_thread(self._muted), True
        mute = {True: "muted", False: "not muted", None: "mute unknown"}[self._mute]
        detail = f"exact zeros for {zeros_for:.1f} s; PipeWire: {mute}"
        if self._mute:
            return self._enter(MUTED, detail, now, speaking, capturing)
        reopened = now - self._restarted_at if self._restarted_at is not None else None  # seconds ago
        recently = reopened is not None and reopened <= CONFIRM_WITHIN_SECONDS + ZERO_SECONDS
        if self._confirmed or recently:
            self._confirmed = True
            since = f"; zeros again {reopened:.1f} s after reopening" if recently else ""
            return self._enter(CONFIRMED, f"{detail}{since}", now, speaking, capturing)
        return self._enter(SUSPECTED, detail, now, speaking, capturing)

    def _enter(self, state: str, detail: str, now: float, speaking: bool, capturing: bool) -> Verdict:
        if self._state == OK:
            self._episode_start = now
        self._state = state
        # With no samples arriving nothing is being captured, whatever the segmenter last saw (a stream that
        # stopped mid-utterance leaves it "capturing" for good), so only zeros wait for a capture to end.
        capturing = capturing and state != NO_DATA
        retry = (
            state in (NO_DATA, SUSPECTED)
            and not speaking
            and not capturing
            and self._recent_restarts(now) < MAX_RESTARTS
        )
        if retry and self._restarted_at is not None and now - self._restarted_at < CONFIRM_WITHIN_SECONDS:
            retry = False  # one reopening per episode: the next verdict confirms or clears it
        return Verdict(state, detail, retry)


def _pactl(*args: str) -> str | None:
    if shutil.which("pactl") is None:
        return None
    try:
        done = subprocess.run(
            ["pactl", *args], capture_output=True, text=True, timeout=PACTL_TIMEOUT_SECONDS, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout if done.returncode == 0 else None


def _volumes(text: str | None) -> dict[str, int]:
    """Channel name to percent, from ``pactl get-*-volume``'s first line."""
    if not text:
        return {}
    first = text.splitlines()[0]
    return {name: int(percent) for name, percent in re.findall(r"([\w-]+): \d+ / +(\d+)%", first)}


def source_muted(node: str | None) -> bool | None:
    """Whether PipeWire mutes ``node`` (a source) or has its volume at zero; None when it cannot say."""
    if not node:
        return None
    mute = _pactl("get-source-mute", node)
    if mute is None:
        return None
    if "yes" in mute.lower():
        return True
    volumes = _volumes(_pactl("get-source-volume", node))
    return bool(volumes) and all(percent == 0 for percent in volumes.values())

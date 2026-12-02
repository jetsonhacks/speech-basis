"""A conversation's memory: the system prompt, and the most recent exchanges, as they were heard.

Each request to the model carries the system prompt, the last few exchanges, and the new line. An exchange is
kept as the person heard it: if they talked over a reply, only the sentences they heard are kept, because
the rest was never said, as far as they know. A reply that failed, or that they heard none of, is not kept.

A reply that used tools (step two) also keeps its tool calls and their results, between the line and the
reply. Without them, the history shows the model answering the time and the weather with no tool behind the
answer, and it copies that: replaying a conversation of ten lines, it then used the tools it should have 3
times in 10, and made up the Jetson's memory; with them, 9 in 10.
"""

from typing import Any


class Conversation:
    """The system prompt and the most recent ``max_turns`` answered exchanges, in memory."""

    def __init__(self, system_prompt: str, max_turns: int = 8) -> None:
        self.system, self._max = system_prompt, max_turns
        self._turns: list[tuple[str, str]] = []
        self._steps: list[list[dict[str, Any]]] = []  # each exchange's tool calls and results, if any

    @property
    def exchanges(self) -> tuple[tuple[str, str], ...]:
        """The kept exchanges, oldest first: each a person's line and what they heard of the reply."""
        return tuple(self._turns)

    @property
    def steps(self) -> tuple[list[dict[str, Any]], ...]:
        """Each kept exchange's tool calls and results, oldest first."""
        return tuple(self._steps)

    def messages(self, line: str) -> list[dict[str, Any]]:
        """What to send to answer ``line``: the system prompt, the kept exchanges in order, then ``line``."""
        messages = [{"role": "system", "content": self.system}] if self.system else []
        for (said, answered), steps in zip(self._turns, self._steps, strict=True):
            messages += [
                {"role": "user", "content": said},
                *steps,
                {"role": "assistant", "content": answered},
            ]
        return [*messages, {"role": "user", "content": line}]

    def add(self, line: str, heard: str, steps: list[dict[str, Any]] | None = None) -> None:
        """Keep an exchange, as heard, with the tool calls and results it took (``steps``); forget the oldest
        beyond the limit. Nothing heard is nothing kept."""
        if not heard:
            return
        self._turns.append((line, heard))
        self._steps.append(list(steps or ()))
        del self._turns[: max(0, len(self._turns) - self._max)]
        del self._steps[: max(0, len(self._steps) - self._max)]

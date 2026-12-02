"""A reply that may use tools: the model answers, or asks for tools, and then answers from what they returned.

    the line -> the model, offered the tools -> text: spoken as it is written (as in step one)
                                             -> tool calls: run them -> the model, given their results -> text

`reply` is an async iterator of text, as step one's reply is, so speaking takes it unchanged and speaks the
first sentence while the rest is still being written. A turn that uses a tool cannot speak until the model
has written its call and the tool has run: for a slow tool the reply says "Let me check." at once, so the
person is not left in silence. Talking over the reply cancels it, and the cancellation reaches the model's
stream and any tool under way.

The model may ask for tools twice in a turn (the weather, then the date, say); a third round is not run.
"""

import asyncio
import json
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any

from ..chat import ChatClient, ToolCall
from . import Tool, call

ROUNDS = 2  # rounds of tool calls in one turn
ACKNOWLEDGMENT = "Let me check. "  # the space ends the sentence, so it is spoken at once
GAVE_UP = "Sorry, I couldn't work that out. "


@dataclass
class Used:
    """One tool the reply ran: what was asked, what it returned, and how long it took."""

    name: str
    arguments: str
    result: dict[str, Any]
    seconds: float


@dataclass
class Turn:
    """What a reply did, for showing afterwards: the tools it ran, and when the model was asked last."""

    used: list[Used] = field(default_factory=list)
    report: Callable[[Used], None] | None = None  # told of each tool as it finishes, to show it at once
    acknowledged: bool = False
    steps: list[dict[str, Any]] = field(default_factory=list)  # the tool calls and results, as messages
    last_asked_at: float | None = None  # the request whose text was spoken, on the monotonic clock


async def reply(
    chat: ChatClient, messages: list[dict[str, Any]], available: list[Tool], turn: Turn
) -> AsyncIterator[str]:
    """The reply to ``messages``, a piece of text at a time, running the tools the model asks for."""
    definitions = [tool.definition() for tool in available]  # the same, in order, on every request
    messages = list(messages)
    for round_ in range(ROUNDS + 1):
        turn.last_asked_at = time.monotonic()
        async for text in chat.stream(messages, tools=definitions):
            yield text
        calls = chat.last.tool_calls
        if not calls:
            return
        if round_ == ROUNDS:
            yield GAVE_UP
            return
        slow = {tool.name for tool in available if tool.slow}
        if not turn.acknowledged and not chat.last.text and any(c.name in slow for c in calls):
            turn.acknowledged = True
            yield ACKNOWLEDGMENT
        results = await asyncio.gather(*(_run(available, c, turn) for c in calls))
        steps = [
            _asked(chat.last.text, calls),
            *(_returned(c, r) for c, r in zip(calls, results, strict=True)),
        ]
        turn.steps += steps
        messages += steps


async def _run(available: list[Tool], request: ToolCall, turn: Turn) -> dict[str, Any]:
    started = time.monotonic()
    result = await call(available, request)
    used = Used(request.name, request.arguments, result, time.monotonic() - started)
    turn.used.append(used)
    if turn.report is not None:
        turn.report(used)
    return result


def _asked(text: str, calls: list[ToolCall]) -> dict[str, Any]:
    """The model's own message asking for ``calls``, as the next request must repeat it."""
    return {
        "role": "assistant",
        "content": text or None,
        "tool_calls": [
            {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments or "{}"}}
            for c in calls
        ],
    }


def _returned(request: ToolCall, result: dict[str, Any]) -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": request.id, "content": json.dumps(result, ensure_ascii=False)}

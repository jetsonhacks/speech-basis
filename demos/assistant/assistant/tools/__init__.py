"""Tools: what the model can ask the application to do, instead of answering from what it knows.

Each request offers the model the tools' definitions (a name, a description and the arguments it takes). The
model either answers, or writes a call to one; the application runs it, sends back what it returned, and
asks again, so the model answers from the result. A tool returns data, never sentences: the model words it,
and speaking makes the words sayable ("10:30 p.m." is said "ten thirty P.M."), as for any reply.

What the model writes is outside data, so a call is checked before it runs: the tool must exist, and its
arguments must be the ones it takes, of the right kinds, and not too long. A check that fails, a tool that
cannot do what was asked (a place it cannot find) or takes too long: each is handed back to the model as
``{"error": ...}``, so it can say what went wrong. A slow tool (one that reaches the network or runs a
script) is marked so: the reply then says a few words while it runs.

The definitions are the same, in the same order, on every request, so the prompt's start does not change
and the server's cache keeps them free after the first turn (see the README).
"""

import asyncio
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from ..chat import ToolCall
from . import calculator, clock, jetson, units, weather

MAX_TEXT = 100  # characters in a string argument: a place's name, not a paragraph
KINDS = {"string": str, "number": (int, float), "integer": int, "boolean": bool}


@dataclass(frozen=True)
class Tool:
    """One tool: how the model is told about it, and what runs when it asks."""

    name: str
    description: str  # for the model: what it is for, and when to use it
    run: Callable[..., Awaitable[dict[str, Any]]]
    parameters: dict[str, dict[str, Any]] = field(default_factory=dict)  # JSON Schema, one entry an argument
    required: tuple[str, ...] = ()
    slow: bool = False  # say a few words while it runs
    timeout_s: float = 10.0

    def definition(self) -> dict[str, Any]:
        """The OpenAI function definition sent with each request."""
        schema = {"type": "object", "properties": self.parameters, "required": list(self.required)}
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": schema},
        }


def tools(location: str | None = None) -> list[Tool]:
    """The assistant's tools; ``location`` is "here" for the weather (None: the tool says it is not known).
    The model is told where here is in the system prompt (see __main__), where it heeds it."""
    place = {"type": "string", "description": "a city, with its state or country if needed; omit it for here"}
    return [
        Tool(
            "date_and_time",
            "The current local date, weekday and time. Given a day other than today, its date and weekday "
            "instead, and how many days away it is: use it for any day and to count days.",
            clock.date_and_time,
            {"day": {"type": "string", "description": "for example next Wednesday, December 25, in 10 days"}},
        ),
        Tool(
            "weather",
            "Current weather and the forecast for the next seven days, anywhere in the world, or here.",
            lambda place=None: weather.weather(place or location),
            {"place": place},
            slow=True,
        ),
        Tool(
            "calculate",
            "Work out arithmetic exactly: + - * /, powers, square roots and percentages.",
            calculator.calculator,
            {"expression": {"type": "string", "description": "for example 17 * 24, or 15% of 80"}},
            ("expression",),
        ),
        Tool(
            "convert_units",
            "Convert a quantity between units of length, mass, volume, area, temperature, speed, time, "
            "pressure, energy, power or angle.",
            units.convert_units,
            {
                "value": {"type": "number"},
                "from_unit": {"type": "string", "description": "for example miles, kg, degrees Fahrenheit"},
                "to_unit": {"type": "string"},
            },
            ("value", "from_unit", "to_unit"),
        ),
        Tool(
            "jetson_device",
            "This computer: its Jetson model, software release, power mode and uptime.",
            jetson.device,
        ),
        Tool(
            "jetson_health",
            "This computer's temperatures, memory, power mode, disk and GPU memory by program.",
            jetson.health,
            slow=True,
            timeout_s=20.0,
        ),
        Tool(
            "jetson_memory",
            "This computer's memory in detail: what is free, cached, and the programs using the most.",
            jetson.memory,
            slow=True,
            timeout_s=20.0,
        ),
    ]


def checked(tool: Tool, arguments: str) -> dict[str, Any]:
    """The call's arguments, once they are the ones ``tool`` takes; ValueError says what is wrong."""
    try:
        given = json.loads(arguments or "{}")
    except ValueError:
        raise ValueError("the arguments are not JSON") from None
    if not isinstance(given, dict):
        raise ValueError("the arguments are not an object")
    for name, value in given.items():
        if name not in tool.parameters:
            raise ValueError(f"{tool.name} takes no argument {name!r}")
        kind = KINDS.get(tool.parameters[name].get("type", "string"), str)
        if not isinstance(value, kind) or isinstance(value, bool) and kind is not bool:
            raise ValueError(f"{name} should be a {tool.parameters[name].get('type', 'string')}")
        if isinstance(value, str) and len(value) > MAX_TEXT:
            raise ValueError(f"{name} is longer than {MAX_TEXT} characters")
    missing = [name for name in tool.required if name not in given]
    if missing:
        raise ValueError(f"{tool.name} needs {', '.join(missing)}")
    return {name: value for name, value in given.items() if value not in ("", None)}


async def call(available: list[Tool], request: ToolCall) -> dict[str, Any]:
    """Run the tool the model asked for, and what it returned; ``{"error": ...}`` if it could not."""
    tool = next((tool for tool in available if tool.name == request.name), None)
    if tool is None:
        return {"error": f"there is no tool called {request.name!r}"}
    try:
        arguments = checked(tool, request.arguments)
        return await asyncio.wait_for(tool.run(**arguments), tool.timeout_s)
    except ValueError as error:
        return {"error": str(error)}
    except TimeoutError:
        return {"error": f"{tool.name} did not answer within {tool.timeout_s:g} seconds"}

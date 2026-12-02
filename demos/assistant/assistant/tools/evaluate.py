"""How well the model chooses tools, and what offering them costs: run against the model setups/llm.sh serves.

    uv run python -m assistant.tools.evaluate [--location "Pasadena, California"]

Each line of evals/tools.jsonl is asked twice. First alone, as the assistant asks a first line (its prompt,
its tools, a fresh conversation), comparing the tools the model calls in its first answer with the line's: any
of its ``expect`` alternatives, each a set of tool names ([] for none, when the model should answer from what
it knows). ``arguments`` checks the weather's place: {} wants none, or here; {"place": "paris"} wants a place
that names Paris. No tool is run. Then all the lines in order, as one conversation, as the assistant holds it:
the tools run, and each turn's history is kept. A model can choose well for a first line and then, seeing its
own earlier answers, stop using the tools, so the conversation is the test that matters. The lines come in a
fixed shuffled order, so one subject does not come in a run, and a turn that calls no tool is still right when
what it needed is in the history it was sent (the weather for the same place, say): it answered from a result
it has, and those turns are counted apart.

Then the prompt: its tokens with the tools and without, how long the server takes to read it from scratch
and when its start is cached, and whether consecutive turns reuse the cache (they should: the prompt's start
does not change from turn to turn).
"""

import argparse
import asyncio
import json
import random
import re
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

import httpx

from ..chat import BASE_URL, ChatClient, LLMError, served, settings_for
from ..conversation import Conversation
from . import tools
from .__main__ import system
from .reply import Turn, reply

LINES = Path(__file__).resolve().parents[2] / "evals" / "tools.jsonl"


@dataclass(frozen=True)
class _Kept:
    """A tool call already in the history: what `judged` reads of a call."""

    name: str
    arguments: str


# A refusal, as both models word one: "I cannot tell stories", "I can only check the weather". Rough, and for
# lines marked to be answered only: those that ask for something not a fact, which a model may think it lacks.
REFUSED = re.compile(r"\b(can ?not|can't|unable to|only (check|tell|help))\b", re.IGNORECASE)


def refused(entry: dict, text: str) -> str | None:
    """Whether a line to be answered (``"answer": true``) was refused instead."""
    return f"refused: {text[:80]!r}" if entry.get("answer") and REFUSED.search(text) else None


def judged(entry: dict, calls: list, location: str) -> str | None:
    """What is wrong with the calls the model made for ``entry``; None when they are right."""
    names = sorted(call.name for call in calls)
    if names not in [sorted(option) for option in entry["expect"]]:
        return f"called {names or 'no tool'}, wanted {' or '.join(str(sorted(o)) for o in entry['expect'])}"
    wanted = entry.get("arguments")
    weather = next((call for call in calls if call.name == "weather"), None)
    if wanted is None or weather is None:
        return None
    try:
        place = str(json.loads(weather.arguments or "{}").get("place") or "").lower()
    except (ValueError, AttributeError):
        return f"weather arguments are not JSON: {weather.arguments!r}"
    if "place" not in wanted:
        here = location.split(",")[0].lower()
        return None if not place or here in place else f"asked the weather for {place!r}, not here"
    return (
        None if wanted["place"] in place else f"asked the weather for {place!r}, wanted {wanted['place']!r}"
    )


async def choices(chat: ChatClient, location: str) -> None:
    entries = [json.loads(line) for line in LINES.read_text().splitlines() if line.strip()]
    definitions = [tool.definition() for tool in tools(location)]
    wrong = []
    for entry in entries:
        try:
            messages = Conversation(system(location)).messages(entry["line"])
            text = "".join([piece async for piece in chat.stream(messages, tools=definitions)])
            problem = judged(entry, chat.last.tool_calls, location) or refused(entry, text)
        except LLMError as error:
            problem = str(error)
        if problem:
            wrong.append((entry["line"], problem))
    print(f"{len(entries) - len(wrong)} of {len(entries)} lines chose as expected")
    for line, problem in wrong:
        print(f"  {line!r}: {problem}")


async def in_conversation(chat: ChatClient, location: str) -> None:
    """All the lines as one conversation, running the tools, as the assistant does."""
    entries = [json.loads(line) for line in LINES.read_text().splitlines() if line.strip()]
    random.Random(0).shuffle(entries)
    conversation, available, wrong, reused = Conversation(system(location)), tools(location), [], 0
    for entry in entries:
        kept = [
            _Kept(c["function"]["name"], c["function"]["arguments"])
            for step in conversation.steps
            for message in step
            for c in message.get("tool_calls") or ()
        ]
        turn = Turn()
        try:
            text = "".join(
                [t async for t in reply(chat, conversation.messages(entry["line"]), available, turn)]
            )
            conversation.add(entry["line"], text.strip(), turn.steps)
            first = {used.name: used for used in reversed(turn.used)}  # each tool once, as first asked
            problem = judged(entry, list(first.values()), location) or refused(entry, text)
            if problem and not turn.used and any(judged(entry, [k], location) is None for k in kept):
                problem, reused = None, reused + 1  # answered from a result it already has
        except LLMError as error:
            problem = str(error)
        if problem:
            wrong.append((entry["line"], problem))
    right = len(entries) - len(wrong)
    print(
        f"\nin one conversation: {right} of {len(entries)} lines right ({reused} from a result already had)"
    )
    for line, problem in wrong:
        print(f"  {line!r}: {problem}")


async def prompt_cost(chat: ChatClient, location: str) -> None:
    """The prompt's size with and without tools, and the time to read it, from scratch and cached."""
    definitions = [tool.definition() for tool in tools(location)]
    async with httpx.AsyncClient(base_url=BASE_URL, timeout=60) as client:

        async def read(question: str, offered, cached: bool) -> dict:
            body = {
                **chat.request_body(Conversation(system(location)).messages(question), offered),
                "stream": False,
            }
            body.update(max_tokens=1, cache_prompt=cached)
            answer = (await client.post("/chat/completions", json=body)).json()
            return {"tokens": answer["usage"]["prompt_tokens"], **answer["timings"]}

        print("\nthe prompt (system prompt and one question)")
        for label, offered in (("without tools", None), ("with the tools", definitions)):
            cold = [await read("Why is the sky blue?", offered, False) for _ in range(3)]
            await read("Why is the sky blue?", offered, True)  # its start, cached
            warm = [
                await read(q, offered, True)
                for q in ("What is a rainbow?", "How do bees fly?", "Where is Peru?")
            ]
            print(
                f"  {label:15} {cold[0]['tokens']:4} tokens; read from scratch in "
                f"{statistics.median(c['prompt_ms'] for c in cold):.0f} ms, with its start cached in "
                f"{statistics.median(w['prompt_ms'] for w in warm):.0f} ms "
                f"(reused {min(w.get('cache_n', 0) for w in warm)} tokens each turn)"
            )


async def main(location: str) -> None:
    async with ChatClient(settings_for(await served())) as chat:
        print(f"{chat.settings.label}, here is {location}\n")
        await choices(chat, location)
        await in_conversation(chat, location)
        await prompt_cost(chat, location)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--location", default="Pasadena, California", help="where here is, for the weather")
    try:
        asyncio.run(main(parser.parse_args().location))
    except (httpx.HTTPError, LLMError) as error:
        sys.exit(f"The model server did not answer: {error}")

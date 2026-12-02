"""A thin client for an OpenAI-compatible chat server, streaming the reply as it is written.

`ChatClient.stream` posts ``{base_url}/chat/completions`` (llama.cpp's llama-server answers it, as do vLLM and
others) and yields each piece of the reply's text as it arrives, so speaking can start on the first sentence
while the rest is still being written. Closing the stream early (when the person talks over the reply)
closes the connection, and the server stops writing. Nothing here depends on which model answers: `served`
asks the server, and `settings_for` gives the sampling its makers recommend, for the two models
setups/llm.sh serves. Another model is another ``base_url`` and ``model``. After a reply, `last` says how
long it took, and, when the request offered tools, which the model asked for instead of answering.
"""

import json
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field, replace
from typing import Any

import httpx

TIMEOUT, UNREACHABLE, REFUSED, MALFORMED, EMPTY, INCOMPLETE = (
    "timeout",
    "unreachable",
    "refused",
    "malformed",
    "empty",
    "incomplete",  # the stream ended before the server said the reply was done
)


MAX_TOOL_CALLS = 4  # in one reply; a model asks for one or two
MAX_ARGUMENTS = 2000  # characters of one call's arguments


class LLMError(RuntimeError):
    """The model server could not be reached, or answered unusably; ``kind`` says how."""

    def __init__(self, message: str, kind: str) -> None:
        super().__init__(message)
        self.kind = kind


BASE_URL = "http://127.0.0.1:8740/v1"  # setups/llm.sh
START = "setups/llm.sh start"


@dataclass(frozen=True)
class ChatSettings:
    """Which server answers, and how it is asked."""

    label: str = "Gemma 4 E2B"  # as shown to people
    base_url: str = BASE_URL  # up to and including /v1
    model: str = "gemma-4-E2B-it"  # the server's --alias
    start: str = START  # how to start it, for the message when it is not running
    timeout_s: float = 60.0  # the whole reply, and any wait for the next piece of it
    max_tokens: int = 200  # a ceiling, not a target: the prompt asks for short replies
    temperature: float | None = 1.0  # Google's recommended sampling for Gemma 4
    top_p: float | None = 0.95
    extra: dict[str, Any] = field(
        default_factory=lambda: {"top_k": 64}
    )  # passed through as the server names it


# The models setups/llm.sh serves, by the alias it gives them.
KNOWN = {
    "gemma-4-E2B-it": ChatSettings(),
    "nemotron-3.5-bolt-e4b": ChatSettings(
        label="Nemotron 3.5 Bolt E4B",
        model="nemotron-3.5-bolt-e4b",
        temperature=1.0,  # NVIDIA's recommended sampling
        top_p=0.95,
        extra={
            "top_k": 64,  # Gemma 4's, which it is built on
            # It thinks by default: a spoken reply cannot wait for that. conversational_mode adds NVIDIA's own
            # instruction to be brief in a spoken conversation to the system prompt.
            "chat_template_kwargs": {"enable_thinking": False, "conversational_mode": True},
        },
    ),
}


async def served(base_url: str = BASE_URL) -> str | None:
    """The model a server is serving, as its ``/models`` names it; None if it cannot say."""
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            models = (await client.get(f"{base_url}/models")).json().get("data") or []
        return str(models[0]["id"]) if models else None
    except (httpx.HTTPError, ValueError, AttributeError, KeyError, TypeError):
        return None


def settings_for(model: str | None, base_url: str = BASE_URL) -> ChatSettings:
    """How to ask ``model``: its makers' sampling if it is one setups/llm.sh serves, else the server's own."""
    if model in KNOWN:
        return replace(KNOWN[model], base_url=base_url)
    if model is None:
        return ChatSettings(base_url=base_url)
    return ChatSettings(label=model, model=model, base_url=base_url, temperature=None, top_p=None, extra={})


@dataclass
class ToolCall:
    """A tool the model asked for: its ``name``, and its ``arguments`` as the model wrote them (JSON text)."""

    id: str
    name: str
    arguments: str


@dataclass
class Reply:
    """How the last reply went: the text written, and its timings, measured here on a monotonic clock."""

    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)  # asked for instead of, or after, any text
    finish_reason: str = ""
    first_token_ms: float | None = None  # request sent until the first text arrived
    total_ms: float = 0.0  # request sent until the reply was complete, or was stopped
    completion_tokens: int | None = None  # as the server reported


class ChatClient:
    """One OpenAI-compatible chat server. Use it as an async context manager, so its connection is reused."""

    def __init__(self, settings: ChatSettings = ChatSettings()) -> None:
        self.settings = settings
        self.last = Reply()
        self._client: httpx.AsyncClient | None = None

    async def __aenter__(self) -> "ChatClient":
        timeout = httpx.Timeout(self.settings.timeout_s, connect=5.0)
        self._client = httpx.AsyncClient(base_url=self.settings.base_url, timeout=timeout)
        return self

    async def __aexit__(self, *_) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def request_body(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None
    ) -> dict[str, Any]:
        """What `stream` sends for ``messages``: also what a measurement must send to measure the same."""
        s = self.settings
        body: dict[str, Any] = {
            **s.extra,
            "model": s.model,
            "messages": messages,
            "max_tokens": s.max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if s.temperature is not None:
            body["temperature"] = s.temperature
        if s.top_p is not None:
            body["top_p"] = s.top_p
        if tools:
            body["tools"] = tools
        return body

    async def stream(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None
    ) -> AsyncIterator[str]:
        """The reply to ``messages``, a piece of text at a time; `LLMError` if there is none to speak.

        With ``tools`` (OpenAI function definitions), the model may ask for some instead of answering, or
        after a few words: they are in `last.tool_calls` once the stream ends, and a reply of tool calls
        alone is not empty.

        A reply that fails after some pieces were given is still an `LLMError`; one stopped by its reader
        (the stream closed early) is not an error, and `last` keeps what was written up to then.
        """
        s, client = self.settings, self._client
        if client is None:
            raise RuntimeError(
                "Use ChatClient as an async context manager: async with ChatClient() as chat: ..."
            )
        started, self.last = time.monotonic(), Reply()
        pieces: list[str] = []
        done = False
        try:
            body = self.request_body(messages, tools)
            async with client.stream("POST", "/chat/completions", json=body) as reply:
                if reply.status_code != 200:
                    raise LLMError(f"The {s.label} server refused: {_detail(await reply.aread())}.", REFUSED)
                async for line in reply.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        done = True
                        break
                    for text in self._read(data):
                        if self.last.first_token_ms is None:
                            self.last.first_token_ms = 1000 * (time.monotonic() - started)
                        pieces.append(text)
                        yield text
        except httpx.TimeoutException as error:
            raise LLMError(f"{s.label} did not answer within {s.timeout_s:g} s.", TIMEOUT) from error
        except httpx.HTTPError as error:
            raise LLMError(
                f"The {s.label} server at {s.base_url} is not reachable. Start it with: {s.start}",
                UNREACHABLE,
            ) from error
        finally:
            self.last.text, self.last.total_ms = "".join(pieces).strip(), 1000 * (time.monotonic() - started)
        if not (done or self.last.finish_reason):  # part of a reply is not a reply
            raise LLMError(f"The {s.label} server stopped before its reply was complete.", INCOMPLETE)
        if not (self.last.text or self.last.tool_calls):
            raise LLMError(f"{s.label} gave an empty reply.", EMPTY)

    def _read(self, data: str) -> list[str]:
        """The text in one streamed chunk; the chunk's finish reason and token count are kept in `last`."""
        try:
            chunk = json.loads(data)
            if not isinstance(chunk, dict):
                raise TypeError("not an object")
            if "error" in chunk:
                raise LLMError(
                    f"The {self.settings.label} server failed: {_message(chunk['error'])}.", REFUSED
                )
            usage = chunk.get("usage") or {}
            if isinstance(usage.get("completion_tokens"), int):
                self.last.completion_tokens = usage["completion_tokens"]
            texts = []
            for choice in chunk.get("choices") or ():
                delta = choice.get("delta") or {}
                if text := delta.get("content"):
                    texts.append(str(text))
                for piece in delta.get("tool_calls") or ():
                    self._tool_piece(piece)
                self.last.finish_reason = str(choice.get("finish_reason") or self.last.finish_reason)
            return texts
        except (ValueError, AttributeError, TypeError) as error:
            raise LLMError(
                f"The {self.settings.label} server answered in a form this program cannot read.", MALFORMED
            ) from error

    def _tool_piece(self, piece: dict[str, Any]) -> None:
        """One streamed piece of a tool call: the first names it, the rest add to its arguments."""
        index, function = int(piece.get("index") or 0), piece.get("function") or {}
        calls = self.last.tool_calls
        if index >= len(calls):
            if index > len(calls) or index >= MAX_TOOL_CALLS:
                raise LLMError(f"The {self.settings.label} server sent tool calls out of order.", MALFORMED)
            calls.append(ToolCall(str(piece.get("id") or f"call_{index}"), "", ""))
        calls[index].name += str(function.get("name") or "")
        calls[index].arguments += str(function.get("arguments") or "")
        if len(calls[index].arguments) > MAX_ARGUMENTS:
            raise LLMError(f"The {self.settings.label} server wrote a tool call too long to use.", MALFORMED)


def _message(error: object) -> str:
    message = error.get("message") if isinstance(error, dict) else error
    return str(message or "unknown error").rstrip(".")


def _detail(payload: bytes) -> str:
    try:
        body = json.loads(payload)
    except ValueError:
        return "no detail"
    detail = body.get("error", body.get("detail")) if isinstance(body, dict) else None
    return _message(detail) if detail else "no detail"

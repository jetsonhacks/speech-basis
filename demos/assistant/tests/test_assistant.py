"""The assistant's own parts: the chat client streams a reply and names its failures; the conversation keeps
only what was heard."""

import json

import httpx
import pytest

from assistant.chat import EMPTY, INCOMPLETE, REFUSED, UNREACHABLE, ChatClient, LLMError
from assistant.conversation import Conversation


def sse(*chunks: dict, done: bool = True) -> bytes:
    lines = [f"data: {json.dumps(chunk)}\n\n" for chunk in chunks]
    return ("".join(lines) + ("data: [DONE]\n\n" if done else "")).encode()


def piece(text: str, finish: str | None = None) -> dict:
    return {"choices": [{"delta": {"content": text}, "finish_reason": finish}]}


def chat_with(handler) -> ChatClient:
    chat = ChatClient()
    chat._client = httpx.AsyncClient(base_url=chat.settings.base_url, transport=httpx.MockTransport(handler))
    return chat


async def reply(chat: ChatClient) -> list[str]:
    return [text async for text in chat.stream([{"role": "user", "content": "Hello."}])]


async def test_the_reply_comes_a_piece_at_a_time_and_is_timed():
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, content=sse(piece("Hello"), piece(" there."), piece("", "stop")))

    chat = chat_with(handler)
    assert await reply(chat) == ["Hello", " there."]
    assert chat.last.text == "Hello there." and chat.last.finish_reason == "stop"
    assert chat.last.first_token_ms is not None
    body = sent[0]
    assert body["model"] == "gemma-4-E2B-it" and body["stream"] is True and body["top_k"] == 64


async def test_a_reply_that_stops_part_way_or_says_nothing_is_an_error():
    incomplete = chat_with(lambda request: httpx.Response(200, content=sse(piece("Hello"), done=False)))
    with pytest.raises(LLMError) as error:
        await reply(incomplete)
    assert error.value.kind == INCOMPLETE
    empty = chat_with(lambda request: httpx.Response(200, content=sse(piece("", "stop"))))
    with pytest.raises(LLMError) as error:
        await reply(empty)
    assert error.value.kind == EMPTY


async def test_a_refusal_and_an_absent_server_say_what_happened():
    refused = chat_with(lambda request: httpx.Response(400, json={"error": {"message": "context too long"}}))
    with pytest.raises(LLMError, match="context too long") as error:
        await reply(refused)
    assert error.value.kind == REFUSED

    def down(request):
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(LLMError, match="Start it with: setups/llm.sh start") as error:
        await reply(chat_with(down))
    assert error.value.kind == UNREACHABLE


async def test_a_reply_closed_by_its_reader_is_not_an_error():
    chat = chat_with(
        lambda request: httpx.Response(200, content=sse(piece("One. "), piece("Two. "), piece("Three.")))
    )
    stream = chat.stream([{"role": "user", "content": "Count."}])
    assert await anext(stream) == "One. "
    await stream.aclose()  # the person talked over it
    assert chat.last.text == "One."


def test_the_conversation_keeps_what_was_heard_and_forgets_the_oldest():
    conversation = Conversation("Be brief.", max_turns=2)
    conversation.add("What time is it?", "It's ten thirty.")
    conversation.add("Tell me a story.", "")  # talked over before a word was heard: nothing kept
    conversation.add("And the weather?", "It's mild.")
    conversation.add("Thanks.", "You're welcome.")
    assert conversation.exchanges == (("And the weather?", "It's mild."), ("Thanks.", "You're welcome."))
    messages = conversation.messages("Bye.")
    assert messages[0] == {"role": "system", "content": "Be brief."}
    assert messages[-1] == {"role": "user", "content": "Bye."}
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user", "assistant", "user"]


def test_each_model_llm_sh_serves_is_asked_as_its_makers_recommend():
    from assistant.chat import settings_for

    nemotron = settings_for("nemotron-3.5-bolt-e4b")
    assert nemotron.label == "Nemotron 3.5 Bolt E4B"
    assert nemotron.extra["chat_template_kwargs"] == {"enable_thinking": False, "conversational_mode": True}
    assert settings_for("gemma-4-E2B-it").extra == {"top_k": 64}
    other = settings_for("some-other-model")
    assert other.model == "some-other-model" and other.temperature is None and other.extra == {}

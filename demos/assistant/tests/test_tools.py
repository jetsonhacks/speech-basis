"""Step two's parts: tool calls arrive in pieces and are put together; the reply runs the tools the model asks
for and answers from their results; what the model writes is checked before anything runs; talking over a
reply stops a tool under way; a day said in words is dated in code; the weather and the Jetson's reports are
read into what the model is given."""

import asyncio
import json
from datetime import date

import httpx

from assistant.chat import ChatClient, ToolCall
from assistant.tools import Tool, call, checked, jetson, tools, weather
from assistant.tools.clock import day_of, read_day
from assistant.tools.reply import ACKNOWLEDGMENT, Turn, reply
from tests.test_assistant import chat_with, piece, sse


def tool_piece(index: int, name: str = "", arguments: str = "", id: str = "") -> dict:
    function = {"name": name, "arguments": arguments} if name else {"arguments": arguments}
    call_ = {"index": index, "function": function, **({"id": id} if id else {})}
    return {"choices": [{"delta": {"tool_calls": [call_]}, "finish_reason": None}]}


def finish(reason: str) -> dict:
    return {"choices": [{"delta": {}, "finish_reason": reason}]}


async def test_a_tool_call_written_in_pieces_is_put_together_and_is_not_an_empty_reply():
    chat = chat_with(
        lambda request: httpx.Response(
            200,
            content=sse(
                tool_piece(0, "weather", '{"pla', id="call_1"),
                tool_piece(0, arguments='ce": "Paris"}'),
                finish("tool_calls"),
            ),
        )
    )
    text = [t async for t in chat.stream([{"role": "user", "content": "Weather in Paris?"}], tools=[{}])]
    assert text == []
    assert chat.last.tool_calls == [ToolCall("call_1", "weather", '{"place": "Paris"}')]


def answers(*responses: bytes):
    """A model server that gives each response in turn, and keeps every request it was sent."""
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, content=responses[len(sent) - 1])

    return chat_with(handler), sent


async def spoken(chat: ChatClient, available: list[Tool], turn: Turn | None = None) -> str:
    messages = [{"role": "user", "content": "What time is it?"}]
    return "".join([text async for text in reply(chat, messages, available, turn or Turn())])


async def test_the_reply_runs_the_tool_and_answers_from_what_it_returned():
    async def now():
        return {"time": "10:30 a.m."}

    chat, sent = answers(
        sse(tool_piece(0, "date_and_time", "{}", id="c1"), finish("tool_calls")),
        sse(piece("It's 10:30 a.m."), piece("", "stop")),
    )
    shown = []
    turn = Turn(report=shown.append)
    assert await spoken(chat, [Tool("date_and_time", "now", now)], turn) == "It's 10:30 a.m."
    assert [used.name for used in shown] == ["date_and_time"]  # told as it ran, to be shown at once
    assert [used.name for used in turn.used] == ["date_and_time"] and not turn.acknowledged
    asked, returned = sent[1]["messages"][-2:]
    assert asked["tool_calls"][0]["function"]["name"] == "date_and_time"
    assert returned == {"role": "tool", "tool_call_id": "c1", "content": '{"time": "10:30 a.m."}'}
    assert (
        sent[0]["tools"] == sent[1]["tools"]
    )  # the same tools on every request: the prompt's start is cached


async def test_a_slow_tool_is_met_with_a_few_words_while_it_runs():
    async def slow():
        return {"conditions": "rain"}

    chat, _ = answers(
        sse(tool_piece(0, "weather", "{}"), finish("tool_calls")),
        sse(piece("Rain today."), piece("", "stop")),
    )
    turn = Turn()
    assert (
        await spoken(chat, [Tool("weather", "weather", slow, slow=True)], turn)
        == ACKNOWLEDGMENT + "Rain today."
    )
    assert turn.acknowledged


async def test_what_the_model_writes_is_checked_before_a_tool_runs():
    place = Tool("weather", "w", None, {"place": {"type": "string"}})
    assert checked(place, '{"place": "Paris"}') == {"place": "Paris"}
    for wrong in (
        '{"city": "Paris"}',
        '{"place": 3}',
        "not json",
        '["Paris"]',
        json.dumps({"place": "x" * 101}),
    ):
        try:
            checked(place, wrong)
        except ValueError:
            continue
        raise AssertionError(f"{wrong!r} was let through")


async def test_an_unknown_tool_a_failing_one_and_a_slow_one_each_come_back_as_an_error():
    async def hangs():
        await asyncio.sleep(10)

    available = [Tool("hangs", "h", hangs, timeout_s=0.05)]
    assert "no tool" in (await call(available, ToolCall("1", "nope", "{}")))["error"]
    assert "did not answer" in (await call(available, ToolCall("2", "hangs", "{}")))["error"]
    assert "takes no argument" in (await call(available, ToolCall("3", "hangs", '{"x": 1}')))["error"]


async def test_talking_over_the_reply_stops_a_tool_under_way():
    started, stopped = asyncio.Event(), asyncio.Event()

    async def lengthy():
        started.set()
        try:
            await asyncio.sleep(10)
        finally:
            stopped.set()

    chat, _ = answers(sse(piece("Okay. "), tool_piece(0, "lengthy", "{}"), finish("tool_calls")))
    text = reply(chat, [{"role": "user", "content": "Go."}], [Tool("lengthy", "l", lengthy)], Turn())
    assert await anext(text) == "Okay. "
    pending = asyncio.ensure_future(anext(text))
    await started.wait()
    pending.cancel()  # what barge-in does to speaking, and so to the reply it is reading
    await asyncio.gather(pending, return_exceptions=True)
    assert stopped.is_set()


def test_a_day_said_in_words_is_dated_in_code_not_by_the_model():
    saturday = date(2026, 11, 28)  # the questions both models got wrong, asked on this day
    assert day_of("next Wednesday", saturday) == {
        "said": "next Wednesday", "date": "2026-12-02", "weekday": "Wednesday", "days_from_today": 4
    }  # fmt: skip
    assert day_of("Christmas", saturday)["days_from_today"] == 27
    assert day_of("December 25", saturday)["weekday"] == "Friday"
    assert day_of("last Monday", saturday)["date"] == "2026-11-23"
    assert day_of("yesterday", saturday)["days_from_today"] == -1
    assert read_day("in three weeks", saturday) == date(2026, 12, 19)
    assert read_day("next Saturday", saturday) == date(2026, 12, 5)  # said on a Saturday: a week away
    assert read_day("January 1", saturday) == date(2027, 1, 1)  # without a year: the next one
    assert read_day("in a week", saturday) == date(2026, 12, 5)
    assert read_day("days", saturday) is None and read_day("fortnight", saturday) is None  # a unit is no day


async def test_a_day_it_cannot_read_comes_back_to_the_model_as_an_error():
    found = await call(tools(), ToolCall("1", "date_and_time", '{"day": "Thanksgiving"}'))
    assert "cannot read 'Thanksgiving' as a day" in found["error"]


async def test_the_weather_names_the_place_it_found_in_its_own_units():
    async def fetch(url, params):
        if "geocoding" in url:
            return {
                "results": [
                    {"name": "Pasadena", "admin1": "Texas", "country": "United States",
                     "country_code": "US", "latitude": 29.7, "longitude": -95.2, "population": 150000},
                    {"name": "Pasadena", "admin1": "California", "country": "United States",
                     "country_code": "US", "latitude": 34.1, "longitude": -118.1, "population": 138000,
                     "timezone": "America/Los_Angeles"},
                ]
            }  # fmt: skip
        assert params["latitude"] == "34.1000" and params["temperature_unit"] == "fahrenheit"
        return {
            "current": {"time": "2026-11-27T10:00", "temperature_2m": 61.4, "apparent_temperature": 59.0,
                        "relative_humidity_2m": 40, "wind_speed_10m": 3.2, "weather_code": 3},
            "daily": {"time": ["2026-11-27"], "temperature_2m_max": [70.2], "temperature_2m_min": [55.0],
                      "weather_code": [61], "precipitation_probability_max": [80]},
        }  # fmt: skip

    found = await weather.weather("Pasadena, CA", fetch)
    assert found["place"] == "Pasadena, California, United States" and found["units"] == "°F, mph"
    assert found["now"]["conditions"] == "overcast skies" and found["now"]["temperature"] == 61
    assert found["days"] == [
        {"date": "2026-11-27", "weekday": "Friday", "conditions": "light rain", "high": 70, "low": 55,
         "chance_of_rain_percent": 80}
    ]  # fmt: skip


async def test_the_weather_keeps_the_places_it_found_but_only_the_most_recent(monkeypatch):
    monkeypatch.setattr(weather, "PLACES_KEPT", 2)
    monkeypatch.setattr(weather, "_places", weather.OrderedDict())
    looked_up = []

    async def fetch(url, params):
        if "geocoding" in url:
            looked_up.append(params["name"])
            return {
                "results": [{"name": params["name"], "country_code": "FR", "latitude": 1, "longitude": 2}]
            }
        return {"current": {}, "daily": {}}

    for place in ("Paris", "Lyon", "Paris", "Nice", "Paris", "Lyon"):
        await weather.weather(place, fetch)
    # Lyon was used longest ago when Nice came, so it was forgotten and looked up again; Paris, used in
    # between, never was.
    assert looked_up == ["Paris", "Lyon", "Nice", "Lyon"]


async def test_the_weather_without_a_place_or_here_says_so():
    available = tools(location=None)
    assert "not been set" in (await call(available, ToolCall("1", "weather", "{}")))["error"]


def test_the_jetson_s_reports_are_trimmed_to_what_an_answer_needs():
    snapshot = {
        "product_model": "nvidia jetson agx thor developer kit",
        "thermal_c": {"tj-thermal": 41.2, "gpu-thermal": 39.6, "bogus": None},
        "memory_kb": {"total": 128767164, "available": 111062784},
        "power": {"nvpmodel_name": "120W"},
        "disk": [{"mount": "/", "used_pct": 46}, {"mount": "/media/someone/usb", "used_pct": 72}],
        "gpu_processes": [
            {"cmd": "parakeet-server", "used_mib": 822},
            {"cmd": "llama-server", "used_mib": 3430},
        ],
        "top_processes": [{"cmd": "x"}] * 5,
    }
    health = jetson.health_from(snapshot)
    assert health["temperatures_c"] == {"junction": 41, "gpu": 40}
    assert (health["memory_total_gb"], health["memory_available_gb"]) == (122.8, 105.9)
    assert health["main_disk_used_percent"] == 46 and "/media" not in json.dumps(health)
    assert [row["program"] for row in health["gpu_memory_by_program"]] == ["llama-server", "parakeet-server"]
    audit = {
        "memory_kb": {"total": 128767164, "available": 111062784, "cached": 26813012, "swap_total": 0},
        "procrank_top": [{"cmd": "llama-server", "pss_kb": 1245181}],
        "default_systemd_target": "graphical.target",
    }
    memory = jetson.memory_from(audit)
    assert memory["programs_using_most"] == [{"program": "llama-server", "memory_mb": 1216}]
    assert memory["file_cache_gb"] == 25.6 and memory["desktop_at_boot"] is True


def test_the_conversation_keeps_each_turn_s_tool_calls_between_the_line_and_the_reply():
    from assistant.conversation import Conversation

    asked = {"role": "assistant", "content": None, "tool_calls": [{"id": "c1"}]}
    returned = {"role": "tool", "tool_call_id": "c1", "content": "{}"}
    conversation = Conversation("Be brief.", max_turns=1)
    conversation.add("What time is it?", "It's ten.", [asked, returned])
    assert [m["role"] for m in conversation.messages("And now?")] == [
        "system", "user", "assistant", "tool", "assistant", "user"
    ]  # fmt: skip
    conversation.add("Thanks.", "You're welcome.")  # the oldest goes, with its tool calls
    assert [m["role"] for m in conversation.messages("Bye.")] == ["system", "user", "assistant", "user"]

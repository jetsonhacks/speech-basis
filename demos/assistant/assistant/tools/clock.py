"""The date and time: what a language model cannot know, since it was trained in the past; and the date of a
day said in words, which it cannot work out reliably either.

Told today is Saturday 28 November, Nemotron put next Wednesday on December 10, and last Monday on the 24th;
Gemma put Christmas on a Saturday, 56 days away. Counting days is arithmetic, and a model's arithmetic is a
guess (see the calculator). So the model passes the words along ("next Wednesday", "December 25", "in ten
days") and this works out the date, its weekday, and how many days from today it is.

It reads days ahead ("tomorrow", "next Wednesday", "December 25"), days past ("yesterday", "last Monday",
"ten days ago") and counted ones ("in three weeks").
"Next Wednesday" is the coming Wednesday, as most people mean it; "next Saturday", said on a Saturday, is a
week away. A date without a year is its next one, today included.
"""

import re
from datetime import date, datetime, timedelta
from typing import Any

from .calculator import read_number

DAY_NAMES = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
MONTHS = (
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
)  # fmt: skip
SHORT_MONTHS = {month[:3]: number for number, month in enumerate(MONTHS, start=1)} | {"sept": 9}
HOLIDAYS = {  # the ones on a fixed date; for the others, the model asks by date
    "new year's day": (1, 1), "new year": (1, 1), "new years": (1, 1), "valentine's day": (2, 14),
    "fourth of july": (7, 4), "independence day": (7, 4), "halloween": (10, 31), "christmas eve": (12, 24),
    "christmas": (12, 25), "christmas day": (12, 25), "new year's eve": (12, 31), "new years eve": (12, 31),
}  # fmt: skip
UNIT_DAYS = {"day": 1, "days": 1, "week": 7, "weeks": 7, "fortnight": 14}
AHEAD = ("this", "next", "coming", "on")
BEHIND = ("last", "past", "previous")
_ISO = re.compile(r"(\d{4})-(\d{1,2})-(\d{1,2})")
_WORD = re.compile(r"[a-z]+(?:'s)?|\d+")


async def date_and_time(day: str | None = None) -> dict[str, Any]:
    """Now, on this computer's clock and in its time zone; with ``day``, that day, and today beside it.

    Given today's date first and the day's below it, Nemotron read out today's date for "two weeks from
    today" 4 times in 5: the answer is the result's own date, and today only what it is counted from."""
    now = datetime.now().astimezone()
    if day:
        return {**day_of(day, now.date()), "today": f"{now:%A} {now.date().isoformat()}"}
    return {
        "weekday": f"{now:%A}",
        "date": now.date().isoformat(),
        # As people say it: given "22:15", a model said "twenty-two fifteen in the afternoon".
        "time": f"{now:%-I:%M} {'a.m.' if now.hour < 12 else 'p.m.'}",
        "time_zone": now.tzname() or "",
    }


def day_of(said: str, today: date) -> dict[str, Any]:
    """The day ``said`` means, from ``today``: its date, weekday, and days from today (before it: negative).
    ValueError, for the model to hear, when the words are not a day this can read."""
    when = read_day(said, today)
    if when is None:
        raise ValueError(
            f"cannot read {said!r} as a day: say it like tomorrow, next Wednesday, last Monday, "
            "December 25, in 10 days, or 2027-03-01"
        )
    weekday = DAY_NAMES[when.weekday()].capitalize()
    return {
        "said": said,
        "date": when.isoformat(),
        "weekday": weekday,
        "days_from_today": (when - today).days,
    }


def read_day(said: str, today: date) -> date | None:
    """The date of the day ``said``, read from ``today``; None when it says no day this knows."""
    text = said.lower().replace("’", "'").replace("-", " ").strip(" .?!")
    if iso := _ISO.fullmatch(text.replace(" ", "-")):
        return _date(*(int(part) for part in iso.groups()))
    text = re.sub(r"^(?:the |on |of )+", "", text)
    if text in HOLIDAYS:
        return _next(today, *HOLIDAYS[text])
    words = [w for w in _WORD.findall(text) if w not in ("st", "nd", "rd", "th", "of", "the")]
    words = [w for w in words if w not in ("from", "now", "today") or len(words) == 1]
    if not words:
        return None
    return _relative(words, today) or _weekday(words, today) or _dated(words, today)


def _relative(words: list[str], today: date) -> date | None:
    """Today, tomorrow, yesterday, and their neighbours; "in three days", "two weeks ago", "10 days later"."""
    named = {"today": 0, "now": 0, "tonight": 0, "tomorrow": 1, "yesterday": -1}
    joined = " ".join(words)
    if joined in named:
        return today + timedelta(days=named[joined])
    if joined in ("day after tomorrow", "day before yesterday"):
        return today + timedelta(days=2 if joined.endswith("tomorrow") else -2)
    sign = -1 if words[-1] == "ago" else 1
    counted = [w for w in words if w not in ("in", "ago", "later", "after", "time")]
    if len(counted) < 2 or counted[-1] not in UNIT_DAYS:  # "days" or "fortnight" alone says no day
        return None
    if len(counted) == 2 and counted[0] in ("a", "an"):  # "in a week", "a fortnight ago"
        number: float | None = 1.0
    else:
        number, end = read_number(counted, 0)
        if number is None or end != len(counted) - 1 or number != int(number) or number > 100_000:
            return None
    return today + timedelta(days=sign * int(number) * UNIT_DAYS[counted[-1]])


def _weekday(words: list[str], today: date) -> date | None:
    """ "Wednesday", "next Wednesday", "this Friday", "last Monday": the coming one, or the one before."""
    lead, name = (words[0], words[1]) if len(words) == 2 else ("", words[0]) if len(words) == 1 else ("", "")
    name = name.removesuffix("'s")
    if name not in DAY_NAMES or (lead and lead not in AHEAD + BEHIND):
        return None
    target = DAY_NAMES.index(name)
    if lead in BEHIND:
        return today - timedelta(days=(today.weekday() - target) % 7 or 7)
    ahead = (target - today.weekday()) % 7
    return today + timedelta(days=ahead or (7 if lead == "next" else 0))


def _dated(words: list[str], today: date) -> date | None:
    """ "December 25", "25 December", "Dec 25th 2027", or "the 20th" (of this month or the next)."""
    numbers = [int(w) for w in words if w.isdigit()]
    months = [month for w in words if (month := _month(w))]
    if len(words) != len(numbers) + len(months) or len(months) > 1 or not 1 <= len(numbers) <= 2:
        return None
    year = next((n for n in numbers if n > 31), None)
    days = [n for n in numbers if n <= 31]
    if len(days) != 1 or (year is not None and not months):
        return None
    if not months:  # "the 20th": this month's, or the next month that has one
        for ahead in range(12):
            month = (today.month - 1 + ahead) % 12 + 1
            found = _date(today.year + (today.month - 1 + ahead) // 12, month, days[0])
            if found and found >= today:
                return found
        return None
    if year is not None:
        return _date(year, months[0], days[0])
    return _next(today, months[0], days[0])


def _month(word: str) -> int | None:
    if word in MONTHS:
        return MONTHS.index(word) + 1
    return SHORT_MONTHS.get(word)


def _next(today: date, month: int, day: int) -> date | None:
    """The next ``month`` ``day`` from today on: this year's or a later one (February 29: a leap year's)."""
    for year in range(today.year, today.year + 9):
        found = _date(year, month, day)
        if found and found >= today:
            return found
    return None


def _date(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None

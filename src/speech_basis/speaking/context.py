"""The stages before normt2s: each rewrites something it would misread into a form it reads well.

``24.6 W`` becomes ``24.6 watts``, ``4B parameters`` becomes ``4 billion parameters``, ``16:9`` after "ratio"
becomes ``16 to 9``, and a phone number becomes words. Each leaves the numbers in it for normt2s to say.
Each stage is a plain function from text to text; `normalize.english` runs them in this order.
"""

import re
from collections.abc import Callable

from .numbers import DIGITS, MONTHS, cardinal, digits, spelled, unit_nouns, unit_symbols, year_words


def _sub(pattern: str, replacement: str | Callable[[re.Match[str]], str], flags: int = 0):
    compiled = re.compile(pattern, flags)
    return lambda text: compiled.sub(replacement, text)


def _chain(*steps: Callable[[str], str]) -> Callable[[str], str]:
    def apply(text: str) -> str:
        for step in steps:
            text = step(text)
        return text

    return apply


# --- addresses: phone numbers, ZIP codes, and extensions, digit by digit --------------------------

_TOLL_FREE = {"800", "888", "877", "866", "855", "844", "833"}


def _phone(*groups: str) -> str:
    return ", ".join(digits(group) for group in groups)


def _north_american(match: re.Match[str]) -> str:
    area, exchange, line = match.group("area"), match.group("exchange"), match.group("line")
    said = (
        (f"{DIGITS[int(area[0])]} hundred" if area in _TOLL_FREE else digits(area))
        + ", "
        + _phone(exchange, line)
    )
    if match.group("plus"):
        return f"plus {digits(match.group('plus'))}, {said}"
    return f"one {said}" if match.group("one") else said


addresses = _chain(
    _sub(
        r"(?:\+(?P<plus>\d{1,3})[ .-]|(?<![\w-])(?P<one>1)-|(?<![\w-]))\(?(?P<area>\d{3})\)?[ .-]?"
        r"(?P<exchange>\d{3})[ .-](?P<line>\d{4})(?![\w-])",
        _north_american,
    ),
    _sub(r"\b(\d{5})-(\d{4})\b", lambda m: f"{digits(m[1])}, {digits(m[2])}"),  # ZIP+4
    _sub(  # a ZIP code: after "ZIP", or a state's two capitals
        r"\b(ZIP(?:\+4)?(?: code)?(?: is)?:? |[A-Z]{2} )(\d{5})\b", lambda m: m[1] + digits(m[2])
    ),
    _sub(r"\b(?:extension|ext\.?) ?(\d{2,6})\b", lambda m: "extension " + digits(m[1]), re.IGNORECASE),
)


# --- network: URLs, e-mail, IP addresses and ports ------------------------------------------------

_TLD = r"(?:com|org|net|io|ai|dev|edu|gov|app|local)"


def _dotted(host: str) -> str:
    return " dot ".join(host.split("."))


def _octet(number: str) -> str:
    """An IP address's part as it is said: "192" is "one ninety-two", "1" is "one", "100" is "one hundred"."""
    if len(number) < 3:
        return cardinal(number)
    hundreds, rest = DIGITS[int(number[0])], number[1:]
    if rest == "00":
        return f"{hundreds} hundred"
    return f"{hundreds} oh {DIGITS[int(rest[1])]}" if rest[0] == "0" else f"{hundreds} {cardinal(rest)}"


def _port(number: str) -> str:
    """A port as it is said: "8080" is "eighty eighty", "8744" "eighty-seven forty-four", and "11434" digit
    by digit."""
    if len(number) != 4 or number[0] == "0" or number.endswith("00"):
        return digits(number) if len(number) > 4 else cardinal(number)
    second = f"oh {DIGITS[int(number[3])]}" if number[2] == "0" else cardinal(number[2:])
    return f"{cardinal(number[:2])} {second}"


def _address(match: re.Match[str], between: str) -> str:
    said = f" {between} ".join(_octet(part) for part in match["ip"].split("."))
    if match["port"]:
        said += f", port {_port(match['port'])},"
    if match["path"]:
        said += " " + " ".join(f"slash {part}" for part in match["path"].strip("/").split("/"))
    return said


def _url(match: re.Match[str]) -> str:
    said = _dotted(match["host"])
    if match["path"]:
        said += " " + " ".join(f"slash {_dotted(part)}" for part in match["path"].strip("/").split("/"))
    return said


def network_for(between: str = "dot") -> Callable[[str], str]:
    """E-mail, URLs, and IP addresses, each part of an address joined by ``between`` ("dot", or "point")."""
    return _chain(
        _sub(r"\b([\w.+-]+)@([\w-]+(?:\.[\w-]+)+)\b", lambda m: f"{_dotted(m[1])} at {_dotted(m[2])}"),
        _sub(
            r"(?:https?://)?\b(?P<ip>(?:\d{1,3}\.){3}\d{1,3})(?::(?P<port>\d{2,5}))?(?P<path>(?:/[\w-]+)+)?"
            r"(?!\w|\.\d)",
            lambda m: _address(m, between),
        ),
        _sub(rf"(?:https?://)?\b(?P<host>(?:[a-z0-9-]+\.)+{_TLD})(?P<path>(?:/[\w-]+)+)?\b", _url),
    )


network = network_for()


# --- identifiers: versions, model names, codes, hashes, power rails -------------------------------

identifiers = _chain(
    _sub(  # v2.0.1-rc3: "version 2.0.1 R C 3"
        r"\bv(\d+(?:\.\d+)*)(?:-(rc|beta|alpha)(\d+))?\b",
        lambda m: f"version {m[1]}" + (f" {spelled(m[2]) if m[2] == 'rc' else m[2]} {m[3]}" if m[2] else ""),
    ),
    _sub(  # a hash after the word that names it, every character
        r"\b(commit|hash|SHA|revision|rev)( )(?=[0-9a-f]*\d)(?=[0-9a-f]*[a-f])([0-9a-f]{7,40})\b",
        lambda m: m[1] + m[2] + spelled(m[3]),
        re.IGNORECASE,
    ),
    # A rail or register name is spelled: VDD_GPU_SOC is "V D D G P U S O C".
    _sub(r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b", lambda m: spelled(m[0])),
    # Qwen3.5-4B is "Qwen 3.5, 4B": a name, its version, its size.
    _sub(
        r"\b([A-Z][a-z]{2,})(\d+(?:\.\d+)?)(?:-(\d+(?:\.\d+)?[BM]))?\b",
        lambda m: f"{m[1]} {m[2]}" + (f", {m[3]}" if m[3] else ""),
    ),
    _sub(r"\b([a-z]{3,})(\d+)\b", r"\1 \2"),  # a program: python3 is "python 3"
    # E43 is "E 43"; SOC012 is "S O C 0 1 2" (a leading zero is a label's, not a number's).
    _sub(r"\b([A-Z]{1,4})(0\d+)\b", lambda m: f"{spelled(m[1])} {spelled(m[2])}"),
    _sub(r"\b([A-Z])([1-9]\d+)\b", r"\1 \2"),
)


# --- quantities normt2s misreads: model sizes, spaced unit letters, mixed numbers, ratios, scores --

quantities = _chain(
    # 4B parameters is "4 billion parameters"; it must run before the spaced byte below ("0 B of swap").
    _sub(r"\b(\d+(?:\.\d+)?) ?B(?= (?:parameters|params|weights|tokens)\b)", r"\1 billion"),
    _sub(r"\b1 B\b", "1 byte"),
    _sub(r"\b(\d+(?:\.\d+)?) B\b", r"\1 bytes"),  # spaced: 0 B of swap; 4B parameters is billion, above
    _sub(r"\b1 W\b", "1 watt"),
    _sub(r"\b(\d+(?:\.\d+)?) W\b", r"\1 watts"),
    _sub(r"\b1 L\b", "1 liter"),
    _sub(r"\b(\d+(?:\.\d+)?) L\b", r"\1 liters"),
    _sub(r"\b1 V\b", "1 volt"),
    _sub(r"\b(\d+(?:\.\d+)?) V\b", r"\1 volts"),
    _sub(r"\b(\d+) (\d+)/(\d+)\b", r"\1 and \2/\3"),  # 2 1/2: "two and one half"
    _sub(r"\b(ratio(?: is| of)?:?) (\d+):(\d+)\b", r"\1 \2 to \3", re.IGNORECASE),
    _sub(r"\b(scored?|score was|score is|won|lost|beat|tied) (\d+)-(\d+)\b", r"\1 \2 to \3", re.IGNORECASE),
)


# --- dates and times normt2s does not read ---------------------------------------------------------


def _slash_date(match: re.Match[str]) -> str:
    month, day, year = int(match[1]), int(match[2]), match[3]
    return f"{MONTHS[month - 1]} {day}, {year}" if 1 <= month <= 12 and 1 <= day <= 31 else match[0]


def _plural(count: str, unit: str) -> str:
    return f"{int(count)} {unit}" + ("" if int(count) == 1 else "s")


def _clock(match: re.Match[str]) -> str:
    hours, minutes, seconds = match["h"], match["m"], match["s"]
    if match["at"]:  # a moment: at 15:42:31 is "at fifteen forty-two and thirty-one seconds"
        return f"{match['at']}{int(hours)}:{minutes} and {_plural(seconds, 'second')}"
    parts = [_plural(hours, "hour"), _plural(minutes, "minute")]  # a duration: took 1:23:15
    return ", ".join(parts) + f", and {_plural(seconds, 'second')}"


_YEAR = (
    r"(?<![\w.,:/$€£+-])(?:1[1-9]\d\d|20\d\d)(?![\w%°]|[.,:/-]\d)"  # 1100-2099, alone: not 1,937 or 1937.5
)
_YEAR_PREPOSITION = r"\b(?:[Ii]n|[Ss]ince|[Uu]ntil|[Tt]ill|[Bb]efore|[Aa]fter|[Dd]uring|[Ff]rom|[Bb]etween)"
_YEARS_AFTER = re.compile(  # normt2s reads only the first: "between 1936 and 1937" ended "one thousand nine…"
    rf"{_YEAR_PREPOSITION} {_YEAR}(?:(?:,| and| or| to| through| until)+ {_YEAR})+"
)
_YEAR_SPAN = re.compile(rf"{_YEAR} ?[–-] ?{_YEAR}")  # 1936–1937: a later year after an earlier one
_YEAR_IN_CONTEXT = re.compile(
    rf"(?<=\bthe ){_YEAR}(?= [A-Z])"  # the 1939 Golden Gate International Exposition
    rf"|(?<=\b[Ee]arly ){_YEAR}|(?<=\b[Ll]ate ){_YEAR}|(?<=\b[Mm]id-){_YEAR}"
    rf"|(?<=\b[Ss]pring of ){_YEAR}|(?<=\b[Ss]ummer of ){_YEAR}|(?<=\b[Ff]all of ){_YEAR}"
    rf"|(?<=\b[Aa]utumn of ){_YEAR}|(?<=\b[Ww]inter of ){_YEAR}"
)


def _say_years(text: str) -> str:
    return re.sub(_YEAR, lambda m: year_words()(int(m[0])), text)


def _before_unit(match: re.Match[str]) -> bool:
    """``between 1500 and 2000 meters`` is a range of a quantity, not of years."""
    after = match.string[match.end() :]
    if re.match(rf" ?(?:{unit_symbols()})(?!\w)", after):
        return True
    word = re.match(r" (\w+)", after)
    return bool(word) and word[1].lower() in unit_nouns()


def _year_span(match: re.Match[str]) -> str:
    first, last = (int(year) for year in re.findall(r"\d{4}", match[0]))
    return f"{year_words()(first)} to {year_words()(last)}" if first < last else match[0]


def years(text: str) -> str:
    """A year normt2s would read as a count, in words: it reads one only right after "in", "between" and the
    like, so ``between 1936 and 1937`` ended "one thousand nine hundred thirty-seven", and so did ``the 1939
    Exposition``. Each year of a list after such a word, a span (``1936–1937``), a year before a name (``the
    1939 Golden Gate…``), and ``early``/``late``/``mid-`` or a season ``of`` a year."""
    text = _YEARS_AFTER.sub(lambda m: m[0] if _before_unit(m) else _say_years(m[0]), text)
    text = _YEAR_SPAN.sub(_year_span, text)
    return _YEAR_IN_CONTEXT.sub(lambda m: year_words()(int(m[0])), text)


dates = _chain(
    _sub(r"\b(\d{4}-\d{2}-\d{2})T(?=\d{2}:\d{2})", r"\1, at "),  # ISO 8601: the date, then the time
    _sub(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b", _slash_date),  # American month/day/year
    _sub(
        r"\b(Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept?|Oct|Nov|Dec)\.? (\d{1,2})\b(?!:)",
        lambda m: f"{next(month for month in MONTHS if month.startswith(m[1][:3]))} {m[2]}",
    ),
    _sub(r"(?P<at>\bat )?\b(?P<h>\d{1,2}):(?P<m>\d{2}):(?P<s>\d{2})\b", _clock),
    years,
)


# --- abbreviations normt2s keeps: street addresses -------------------------------------------------

abbreviations = _chain(
    _sub(r"\b([A-Z][a-z]+) St\.(?=[\s,]|$)", r"\1 Street"),  # Elm St. is a street; St. Louis is not
    _sub(r"\b([A-Z][a-z]+) Ave\.(?=[\s,]|$)", r"\1 Avenue"),
    _sub(r"\bApt\. ?", "Apartment "),
)

"""The weather: Open-Meteo's current conditions and seven-day forecast for a place.

Open-Meteo (open-meteo.com) is free and needs no account or key. Two requests answer a question: the
geocoding API turns the place as written ("Pasadena, California") into coordinates, and the forecast API
returns its current conditions and seven days, in the place's own time zone. A place, once found, is kept,
so later questions make only the forecast request.

A name alone is often ambiguous (the first "Pasadena" is in Texas), so what follows a comma narrows the
matches: a state or region, a US state's abbreviation, or a country or its code. With nothing after a comma,
or nothing that matches, the most populous match is used. The result names the place it found, so a wrong
one is heard as wrong, not hidden. Temperatures are in Fahrenheit where people use it, else in Celsius.

Reading the place and the day from the person's words is not done here: the model passes the place, and
picks the day from the seven it is given.
"""

from collections import OrderedDict
from datetime import date
from typing import Any

import httpx

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
TIMEOUT_S = 5.0
PLACES_KEPT = 32  # places found, kept so a second forecast needs no second lookup
FORECAST_DAYS = 7
CLIENT = "speech-basis-assistant"  # how requests name themselves
FAHRENHEIT_COUNTRIES = frozenset({"US", "PR", "GU", "VI", "AS", "MP", "LR", "MM", "BS", "BZ", "KY", "PW"})
CONDITIONS = {  # WMO weather codes, as Open-Meteo documents them
    0: "clear skies",
    1: "mostly clear skies",
    2: "partly cloudy skies",
    3: "overcast skies",
    45: "fog",
    48: "freezing fog",
    51: "light drizzle",
    53: "drizzle",
    55: "heavy drizzle",
    56: "light freezing drizzle",
    57: "freezing drizzle",
    61: "light rain",
    63: "rain",
    65: "heavy rain",
    66: "light freezing rain",
    67: "freezing rain",
    71: "light snow",
    73: "snow",
    75: "heavy snow",
    77: "snow grains",
    80: "light showers",
    81: "showers",
    82: "violent showers",
    85: "light snow showers",
    86: "heavy snow showers",
    95: "thunderstorms",
    96: "thunderstorms with hail",
    99: "thunderstorms with heavy hail",
}
US_STATES = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California",
    "CO": "Colorado", "CT": "Connecticut", "DE": "Delaware", "DC": "District of Columbia",
    "FL": "Florida", "GA": "Georgia", "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois", "IN": "Indiana",
    "IA": "Iowa", "KS": "Kansas", "KY": "Kentucky", "LA": "Louisiana", "ME": "Maine", "MD": "Maryland",
    "MA": "Massachusetts", "MI": "Michigan", "MN": "Minnesota", "MS": "Mississippi", "MO": "Missouri",
    "MT": "Montana", "NE": "Nebraska", "NV": "Nevada", "NH": "New Hampshire", "NJ": "New Jersey",
    "NM": "New Mexico", "NY": "New York", "NC": "North Carolina", "ND": "North Dakota", "OH": "Ohio",
    "OK": "Oklahoma", "OR": "Oregon", "PA": "Pennsylvania", "RI": "Rhode Island", "SC": "South Carolina",
    "SD": "South Dakota", "TN": "Tennessee", "TX": "Texas", "UT": "Utah", "VT": "Vermont",
    "VA": "Virginia", "WA": "Washington", "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming",
}  # fmt: skip
COUNTRY_ALIASES = {"usa": "us", "u.s.": "us", "u.s.a.": "us", "united states of america": "us", "uk": "gb"}

_places: OrderedDict[str, dict[str, Any]] = OrderedDict()  # each place as written, the last used last


class _Unavailable(Exception):
    """The service could not be reached or read; the message is for the model."""


async def weather(place: str | None, fetch=None) -> dict[str, Any]:
    """The weather where ``place`` names; ``{"error": ...}`` when there is none to give."""
    if not place:
        return {"error": "no place was named, and where here is has not been set (--location)"}
    fetch = fetch or _get
    try:
        found = _places.get(place) or await _geocode(place, fetch)
        if found is None:
            return {"error": f"no place called {place} was found"}
        _remember(place, found)
        return await _forecast(found, fetch)
    except _Unavailable as error:
        return {"error": str(error)}


def _remember(place: str, found: dict[str, Any]) -> None:
    """Keep ``place`` as the most recent; past `PLACES_KEPT`, forget the one used longest ago."""
    _places[place] = found
    _places.move_to_end(place)
    while len(_places) > PLACES_KEPT:
        _places.popitem(last=False)


async def _get(url: str, params: dict[str, Any]) -> dict[str, Any]:
    try:
        async with httpx.AsyncClient(timeout=TIMEOUT_S, headers={"User-Agent": CLIENT}) as client:
            reply = await client.get(url, params=params)
        reply.raise_for_status()
        return reply.json()
    except httpx.TimeoutException:
        raise _Unavailable(f"the weather service did not answer within {TIMEOUT_S:g} seconds") from None
    except (httpx.HTTPError, ValueError):
        raise _Unavailable("the weather service could not be reached") from None


async def _geocode(location: str, fetch) -> dict[str, Any] | None:
    """The place ``location`` names: its first part searched, the rest choosing among the matches."""
    name, _, rest = (part.strip() for part in location.partition(","))
    found = await fetch(GEOCODING_URL, {"name": name, "count": 10, "language": "en", "format": "json"})
    matches = [row for row in found.get("results") or () if isinstance(row, dict)]
    if not matches:
        return None
    row = next((row for row in matches if _narrows(rest, row)), None) if rest else None
    row = row or max(matches, key=lambda row: row.get("population") or 0)
    try:
        return {
            "name": ", ".join(str(row[key]) for key in ("name", "admin1", "country") if row.get(key)),
            "latitude": float(row["latitude"]),
            "longitude": float(row["longitude"]),
            "timezone": str(row.get("timezone") or "auto"),
            "fahrenheit": str(row.get("country_code") or "").upper() in FAHRENHEIT_COUNTRIES,
        }
    except (KeyError, TypeError, ValueError):
        raise _Unavailable("the weather service's answer could not be read") from None


def _narrows(rest: str, row: dict[str, Any]) -> bool:
    """Whether what follows the comma ("California", "CA", "France", "FR") names this match's region or
    country."""
    region, country = str(row.get("admin1") or "").lower(), str(row.get("country") or "").lower()
    code = str(row.get("country_code") or "").lower()
    for part in (part.strip().lower() for part in rest.split(",") if part.strip()):
        part = COUNTRY_ALIASES.get(part, part)
        state = US_STATES.get(part.upper(), "").lower()
        if not (part in region or part == code or part in country or (state and state == region)):
            return False
    return True


async def _forecast(place: dict[str, Any], fetch) -> dict[str, Any]:
    """``place``'s current conditions and seven days, in its own units."""
    fahrenheit = place["fahrenheit"]
    found = await fetch(
        FORECAST_URL,
        {
            "latitude": f"{place['latitude']:.4f}",
            "longitude": f"{place['longitude']:.4f}",
            "current": "temperature_2m,relative_humidity_2m,apparent_temperature,weather_code,wind_speed_10m",
            "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
            "timezone": place["timezone"],
            "forecast_days": FORECAST_DAYS,
            "temperature_unit": "fahrenheit" if fahrenheit else "celsius",
            "wind_speed_unit": "mph" if fahrenheit else "kmh",
        },
    )
    try:
        now, daily = found["current"], found["daily"]
        chances = daily.get("precipitation_probability_max") or [None] * len(daily["time"])
        days = [
            {
                "date": day,
                "weekday": f"{date.fromisoformat(day):%A}",  # a model is unreliable at working it out
                "conditions": CONDITIONS.get(int(code), "unsettled weather"),
                "high": round(float(high)),
                "low": round(float(low)),
                "chance_of_rain_percent": None if chance is None else round(float(chance)),
            }
            for day, high, low, code, chance in zip(
                daily["time"],
                daily["temperature_2m_max"],
                daily["temperature_2m_min"],
                daily["weather_code"],
                chances,
                strict=True,
            )
        ]
        return {
            "place": place["name"],
            "units": "°F, mph" if fahrenheit else "°C, km/h",
            "now": {
                "local_time": str(now["time"]).replace("T", " "),
                "conditions": CONDITIONS.get(int(now["weather_code"]), "unsettled weather"),
                "temperature": round(float(now["temperature_2m"])),
                "feels_like": round(float(now["apparent_temperature"])),
                "humidity_percent": round(float(now["relative_humidity_2m"])),
                "wind": round(float(now["wind_speed_10m"])),
            },
            "days": days,
        }
    except (KeyError, TypeError, ValueError):
        raise _Unavailable("the weather service's answer could not be read") from None

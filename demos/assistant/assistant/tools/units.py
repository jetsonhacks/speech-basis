"""Unit conversion, worked out exactly: "100 miles in kilometers" is approximately 160.93 kilometers.

The model passes the quantity and the two units as it would say them ("miles", "km", "degrees Fahrenheit"),
and Pint works the conversion out: its factors, temperature offsets, and the check that both units measure
the same thing. Pint is used for its arithmetic only, never to read a unit's name: its own parser takes "C"
for coulomb, "F" for farad and "in" for inch. Names become units only through `VOCABULARY`. A name that is
several units ("ounces" by weight or by volume, "tons") is taken as the one that measures what the other
unit does; units that measure different things, a temperature below absolute zero, or a name not in the
vocabulary are refused in so many words, never guessed at.

Reading the quantity and units from the person's words, and from the conversation before, is not done
here: the model passes them.
"""

import asyncio
import math
from dataclasses import dataclass
from typing import Any

LENGTH, MASS, TEMPERATURE, VOLUME, AREA = "length", "mass", "temperature", "volume", "area"
SPEED, TIME, PRESSURE, ENERGY, POWER, ANGLE = "speed", "time", "pressure", "energy", "power", "angle"


@dataclass(frozen=True)
class Unit:
    id: str  # as the corpora and logs name it
    pint: str  # Pint's expression for it
    kind: str  # what it measures, as said in a refusal
    singular: str
    plural: str


#: id, Pint's expression ("" for the id), kind, singular, plural, then other names (abbreviations, spellings).
_ROWS: tuple[tuple[str, ...], ...] = (
    ("meter", "", LENGTH, "meter", "meters", "metre", "metres", "m"),
    ("kilometer", "", LENGTH, "kilometer", "kilometers", "kilometre", "kilometres", "km", "kms", "k m"),
    ("centimeter", "", LENGTH, "centimeter", "centimeters", "centimetre", "centimetres", "cm"),
    ("millimeter", "", LENGTH, "millimeter", "millimeters", "millimetre", "millimetres", "mm"),
    ("mile", "", LENGTH, "mile", "miles", "mi"),
    ("foot", "", LENGTH, "foot", "feet", "ft"),
    ("inch", "", LENGTH, "inch", "inches"),
    ("yard", "", LENGTH, "yard", "yards", "yd", "yds"),
    ("nautical_mile", "", LENGTH, "nautical mile", "nautical miles"),
    ("light_year", "", LENGTH, "light year", "light years"),
    ("gram", "", MASS, "gram", "grams", "gramme", "grammes", "g"),
    ("kilogram", "", MASS, "kilogram", "kilograms", "kilo", "kilos", "kg", "kgs"),
    ("milligram", "", MASS, "milligram", "milligrams", "mg"),
    ("pound", "", MASS, "pound", "pounds", "lb", "lbs"),
    ("ounce", "", MASS, "ounce", "ounces", "oz"),
    ("stone", "", MASS, "stone", "stone", "stones"),
    ("metric_ton", "", MASS, "metric ton", "metric tons", "tonne", "tonnes", "metric tonne", "metric tonnes"),
    ("short_ton", "", MASS, "US ton", "US tons", "short ton", "short tons", "us ton", "us tons"),
    ("degC", "", TEMPERATURE, "degree Celsius", "degrees Celsius", "celsius", "centigrade", "c"),
    ("degF", "", TEMPERATURE, "degree Fahrenheit", "degrees Fahrenheit", "fahrenheit", "f"),
    ("kelvin", "", TEMPERATURE, "kelvin", "kelvin", "kelvins", "degrees kelvin"),
    ("liter", "", VOLUME, "liter", "liters", "litre", "litres", "l"),
    ("milliliter", "", VOLUME, "milliliter", "milliliters", "millilitre", "millilitres", "ml"),
    ("gallon", "", VOLUME, "gallon", "gallons", "gal", "us gallon", "us gallons"),
    ("imperial_gallon", "", VOLUME, "imperial gallon", "imperial gallons", "uk gallon", "uk gallons"),
    ("quart", "", VOLUME, "quart", "quarts", "qt"),
    ("pint", "", VOLUME, "pint", "pints"),
    ("imperial_pint", "", VOLUME, "imperial pint", "imperial pints", "uk pint", "uk pints"),
    ("cup", "", VOLUME, "cup", "cups"),
    ("fluid_ounce", "", VOLUME, "fluid ounce", "fluid ounces", "fl oz", "floz", "fluid oz"),
    ("tablespoon", "", VOLUME, "tablespoon", "tablespoons", "tbsp", "tbs"),
    ("teaspoon", "", VOLUME, "teaspoon", "teaspoons", "tsp"),
    ("cubic_meter", "meter ** 3", VOLUME, "cubic meter", "cubic meters", "cubic metre", "cubic metres"),
    ("cubic_foot", "", VOLUME, "cubic foot", "cubic feet"),
    ("cubic_inch", "", VOLUME, "cubic inch", "cubic inches"),
    ("cubic_centimeter", "", VOLUME, "cubic centimeter", "cubic centimeters", "cc", "ccs"),
    (
        "square_meter",
        "meter ** 2",
        AREA,
        "square meter",
        "square meters",
        "square metre",
        "square metres",
        "sq m",
    ),
    ("square_kilometer", "kilometer ** 2", AREA, "square kilometer", "square kilometers", "sq km"),
    ("square_foot", "", AREA, "square foot", "square feet", "sq ft"),
    ("square_inch", "", AREA, "square inch", "square inches", "sq in"),
    ("square_yard", "", AREA, "square yard", "square yards"),
    ("square_mile", "", AREA, "square mile", "square miles", "sq mi"),
    ("acre", "", AREA, "acre", "acres"),
    ("hectare", "", AREA, "hectare", "hectares"),
    ("mile_per_hour", "", SPEED, "mile per hour", "miles per hour", "mph", "miles an hour", "mile an hour"),
    (
        "kilometer_per_hour",
        "",
        SPEED,
        "kilometer per hour",
        "kilometers per hour",
        "kph",
        "kmh",
        "km per hour",
        "km per h",
        "kilometres per hour",
        "kilometers an hour",
        "kilometres an hour",
    ),
    ("meter_per_second", "", SPEED, "meter per second", "meters per second", "m per s", "metres per second"),
    ("knot", "", SPEED, "knot", "knots"),
    ("millisecond", "", TIME, "millisecond", "milliseconds", "ms"),
    ("second", "", TIME, "second", "seconds", "secs"),
    ("minute", "", TIME, "minute", "minutes", "mins"),
    ("hour", "", TIME, "hour", "hours", "hrs"),
    ("day", "", TIME, "day", "days"),
    ("week", "", TIME, "week", "weeks"),
    ("psi", "", PRESSURE, "psi", "psi", "pounds per square inch", "pound per square inch"),
    ("bar", "", PRESSURE, "bar", "bar", "bars"),
    ("atmosphere", "", PRESSURE, "atmosphere", "atmospheres", "atm"),
    ("kilopascal", "", PRESSURE, "kilopascal", "kilopascals", "kpa"),
    ("pascal", "", PRESSURE, "pascal", "pascals", "pa"),
    ("joule", "", ENERGY, "joule", "joules"),
    ("kilojoule", "", ENERGY, "kilojoule", "kilojoules", "kj"),
    ("kilocalorie", "", ENERGY, "kilocalorie", "kilocalories", "kcal"),
    ("kilowatt_hour", "", ENERGY, "kilowatt hour", "kilowatt hours", "kwh"),
    ("watt", "", POWER, "watt", "watts"),
    ("kilowatt", "", POWER, "kilowatt", "kilowatts", "kw"),
    ("horsepower", "", POWER, "horsepower", "horsepower", "hp", "horse power"),
    ("degree", "", ANGLE, "degree", "degrees"),
    ("radian", "", ANGLE, "radian", "radians"),
)
VOCABULARY = {row[0]: Unit(row[0], row[1] or row[0], *row[2:5]) for row in _ROWS}
#: A name that is several units: the one meant is the one of the other unit's kind, not that unit itself.
#: Bare "degrees" is an angle or a temperature; said with Celsius it is taken as Fahrenheit, and said so.
SHARED: dict[tuple[str, ...], tuple[str, ...]] = {
    ("ounce",): ("ounce", "fluid_ounce"),
    ("ounces",): ("ounce", "fluid_ounce"),
    ("oz",): ("ounce", "fluid_ounce"),
    ("degree",): ("degree", "degC", "degF"),
    ("degrees",): ("degree", "degC", "degF"),
    ("ton",): ("short_ton", "metric_ton"),
    ("tons",): ("short_ton", "metric_ton"),
}
_NAMES: dict[tuple[str, ...], tuple[str, ...]] = {}
for _row in _ROWS:
    for _name in _row[3:]:
        _NAMES.setdefault(tuple(_name.lower().split()), (_row[0],))
for _words in [("degree",), ("degrees",), ("deg",)]:
    for _scale, _unit in (("celsius", "degC"), ("c", "degC"), ("fahrenheit", "degF"), ("f", "degF")):
        _NAMES[(*_words, _scale)] = (_unit,)
_NAMES.update(SHARED)


class _Refused(ValueError):
    """The conversion cannot be made; the message says why, for the model to pass on."""


class _Unclear(_Refused):
    """A unit's name could mean two things; the message asks which."""


_registry: Any = None


def _pint() -> Any:
    """Pint's unit registry, made once (about a quarter of a second)."""
    global _registry
    if _registry is None:
        import pint

        _registry = pint.UnitRegistry()
    return _registry


async def convert_units(value: float, from_unit: str, to_unit: str) -> dict[str, Any]:
    """The tool: ``value`` in ``from_unit``, in ``to_unit``; ``{"error": ...}`` if it cannot be converted."""
    try:
        source_ids, target_ids = _ids(from_unit), _ids(to_unit)
        await asyncio.to_thread(_pint)  # made off the event loop, the first time
        said, converted, exact = convert(float(value), source_ids, target_ids)
    except _Refused as error:
        return {"error": str(error)}
    return {"from": said, "to": converted, "exact": exact}  # not exact: say "about"


def _ids(name: str) -> tuple[str, ...]:
    """The units a name is: "km" is the kilometer, "°C" the degree Celsius, "km/h" the kilometer per hour;
    "ounces" is two, the ounce by weight and by volume."""
    words = name.lower().replace("°", " degrees ").replace("/", " per ").replace(".", " ").split()
    ids = _NAMES.get(tuple(words))
    if not ids:
        raise _Refused(f"I don't know the unit {name!r}.")
    return ids


def _choose(ids: tuple[str, ...], other: Unit) -> Unit:
    """The one of a shared name's units that measures what ``other`` does, other than ``other``."""
    if len(ids) == 1:
        return VOCABULARY[ids[0]]
    fits = [VOCABULARY[id] for id in ids if VOCABULARY[id].kind == other.kind and id != other.id]
    if len(fits) > 1:
        raise _Unclear(f"Do you mean {' or '.join(unit.plural for unit in fits)}?")
    return fits[0] if fits else VOCABULARY[ids[0]]  # measures something else: the kind check says so


def convert(value: float, source_ids: tuple[str, ...], target_ids: tuple[str, ...]) -> tuple[str, str, bool]:
    """``value`` in the source and in the target, each as said, and whether the target's is exact; checked:
    the same kind of thing, and not below absolute zero."""
    # Each side names one unit or more: its first is the one meant, unless a name is shared.
    first_source, first_target = VOCABULARY[source_ids[0]], VOCABULARY[target_ids[0]]
    if len(source_ids) > 1 and len(target_ids) > 1:
        raise _Unclear(f"Which {first_source.plural} do you mean?")
    if len(source_ids) > 1:
        target, source = first_target, _choose(source_ids, first_target)
    else:
        source, target = first_source, _choose(target_ids, first_source)
    if source.kind != target.kind:
        raise _Refused(
            f"I can't convert {source.plural} to {target.plural}: {_measures(source)}, and "
            f"{_measures(target)}."
        )
    measured = _pint().Quantity(value, source.pint)
    if source.kind == TEMPERATURE and measured.to("kelvin").magnitude < -1e-9:
        raise _Refused("That's colder than absolute zero, so it can't be converted.")
    result = measured.to(target.pint).magnitude
    said = float(_rounded(result).replace(",", ""))
    exact = math.isclose(said, result, rel_tol=1e-9, abs_tol=1e-12)
    return _amount(value, source), _amount(result, target), exact


def _measures(unit: Unit) -> str:
    return f"{unit.plural} measure{'s' if unit.plural == unit.singular else ''} {unit.kind}"


def _amount(value: float, unit: Unit, implied: bool = False) -> str:
    """``value`` and its unit as said: "160.93 kilometers", "1 foot"; one said as "a meter" is "one meter"."""
    number = _rounded(value)
    if number in ("1", "-1"):
        return f"{'one' if implied else number} {unit.singular}"
    return f"{number} {unit.plural}"


def _rounded(value: float) -> str:
    """As much precision as is useful aloud: whole numbers from 1,000, two decimal places from 10, four
    significant figures under 10, with thousands separated and no trailing zeros."""
    size = abs(value)
    if size >= 1000:
        text = f"{round(value):,}"
    elif size >= 10:
        text = f"{value:.2f}"
    elif size == 0:
        text = "0"
    else:
        decimals = max(0, 3 - math.floor(math.log10(size)))
        text = f"{value:.{decimals}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text

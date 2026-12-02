"""The calculator and the unit converter work numbers out exactly."""

import asyncio

import pytest

from assistant.tools.calculator import CalculationError, calculate, calculator, format_number
from assistant.tools.units import convert_units


@pytest.mark.parametrize(
    ("request_", "expression", "spoken"),
    [
        ("What's seventeen times twenty-four?", "17 * 24", "17 times 24 is 408."),
        ("Calculate 125 divided by five.", "125 / 5", "125 divided by 5 is 25."),
        ("What's 20 percent of 150?", "20 / 100 * 150", "20 percent of 150 is 30."),
        ("What is 17 plus 28?", "17 + 28", "17 plus 28 is 45."),
        ("what's 15% of 80", "15 / 100 * 80", "15 percent of 80 is 12."),
        ("Hey, can you work out 12 times 12 please?", "12 * 12", "12 times 12 is 144."),
        ("17 x 24", "17 * 24", "17 times 24 is 408."),
        ("17 × 24", "17 * 24", "17 times 24 is 408."),
        ("(2+3)*4", "( 2 + 3 ) * 4", "(2 plus 3) times 4 is 20."),
        ("ninety-nine minus forty-two", "99 - 42", "99 minus 42 is 57."),
        ("one hundred and five minus 5", "105 - 5", "105 minus 5 is 100."),
        ("a hundred plus a thousand", "100 + 1000", "100 plus 1000 is 1100."),
        ("three point five times two", "3.5 * 2", "3.5 times 2 is 7."),
        ("two thousand three hundred divided by 4", "2300 / 4", "2300 divided by 4 is 575."),
        ("1,000 / 8", "1000 / 8", "1000 divided by 8 is 125."),
        ("what's 9 squared", "9 ** 2", "9 squared is 81."),
        ("two to the power of ten", "2 ** 10", "2 to the power of 10 is 1024."),
        ("what is the square root of 144", "sqrt(144)", "the square root of 144 is 12."),
        ("negative 5 plus 3", "- 5 + 3", "negative 5 plus 3 is -2."),
    ],
)
def test_phrasings_become_one_calculation(request_, expression, spoken):
    calculation = calculate(request_)
    assert calculation.expression == expression and calculation.spoken == spoken


@pytest.mark.parametrize(
    ("request_", "spoken"),
    [
        ("add 3 and 4", "3 plus 4 is 7."),
        ("Can you add twenty five and seventeen?", "25 plus 17 is 42."),
        ("subtract three from ten", "10 minus 3 is 7."),
        ("multiply six by seven", "6 times 7 is 42."),
        ("divide 10 by 4", "10 divided by 4 is 2.5."),
        ("what is 3 added to 4", "3 plus 4 is 7."),
    ],
)
def test_spoken_commands_name_their_operands_in_order(request_, spoken):
    assert calculate(request_).spoken == spoken


def test_answers_are_said_as_whole_numbers_or_six_figures():
    assert calculate("1 divided by 3").answer == "0.333333"
    assert format_number(408.0) == "408" and format_number(2.5) == "2.5"


@pytest.mark.parametrize(
    ("request_", "message"),
    [
        ("what's 5 plus", "isn't complete"),
        ("what's 12 times", "isn't complete"),
        ("what is the square root of", "isn't complete"),
        ("what is 7", "didn't hear a calculation"),
        ("tell me a joke", "don't know what “joke” means"),
        ("what is 5 or 6 times 2", "don't know what “or” means"),
        ("what's the weather", "don't know what “weather” means"),
        ("what is 7 divided by 0", "can't divide by zero"),
        ("two to the power of a million", "too large"),
        ("ten to the power of ninety", "too large for me to say"),
        ("square root of negative 4", "no real square root"),
        ("5 % 3", "isn't complete"),
    ],
)
def test_unsupported_or_malformed_requests_are_refused_with_a_reason(request_, message):
    with pytest.raises(CalculationError, match=message):
        calculate(request_)


@pytest.mark.parametrize(
    "request_",
    [
        "__import__('os').system('ls')",
        "open('/etc/passwd').read()",
        "().__class__.__bases__[0]",
        "lambda: 1",
        "2 ** 2 ** 2 ** 2 ** 2",
    ],
)
def test_code_is_never_run(request_, monkeypatch):
    monkeypatch.setattr("builtins.eval", lambda *args: pytest.fail("eval was called"))
    try:
        calculation = calculate(request_)
    except CalculationError:
        return
    assert isinstance(calculation.value, float)  # only arithmetic gets this far


def test_the_calculator_reads_powers_as_a_model_writes_them_and_refuses_with_a_reason():
    assert asyncio.run(calculator("2 ** 10")) == {"calculation": "2 to the power of 10", "result": "1024"}
    assert asyncio.run(calculator("7 / 0")) == {"error": "I can't divide by zero."}


@pytest.mark.parametrize(
    ("value", "source", "target", "converted"),
    [
        (100, "miles", "km", {"from": "100 miles", "to": "160.93 kilometers", "exact": False}),
        (72, "°F", "°C", {"from": "72 degrees Fahrenheit", "to": "22.22 degrees Celsius", "exact": False}),
        (5, "feet", "cm", {"from": "5 feet", "to": "152.4 centimeters", "exact": True}),
        (8, "ounces", "grams", {"from": "8 ounces", "to": "226.8 grams", "exact": False}),  # ounces by weight
        (8, "fl oz", "ml", {"from": "8 fluid ounces", "to": "236.59 milliliters", "exact": False}),
        (60, "mph", "km/h", {"from": "60 miles per hour", "to": "96.56 kilometers per hour", "exact": False}),
        (
            1,
            "C",
            "F",
            {"from": "1 degree Celsius", "to": "33.8 degrees Fahrenheit", "exact": True},
        ),  # not coulombs
    ],
)
def test_units_are_converted_and_said_as_people_say_them(value, source, target, converted):
    assert asyncio.run(convert_units(value, source, target)) == converted


@pytest.mark.parametrize(
    ("value", "source", "target", "reason"),
    [
        (10, "miles", "pounds", "miles measure length, and pounds measure mass"),
        (-500, "degrees celsius", "kelvin", "colder than absolute zero"),
        (2, "furlongs", "m", "don't know the unit"),
        (1, "ton", "kg", "US tons or metric tons"),
    ],
)
def test_a_conversion_that_cannot_be_made_says_why(value, source, target, reason):
    assert reason in asyncio.run(convert_units(value, source, target))["error"]

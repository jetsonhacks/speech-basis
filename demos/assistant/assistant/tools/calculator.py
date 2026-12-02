"""Arithmetic, worked out exactly, without running anything the model wrote.

A language model is unreliable at arithmetic, and a calculator is not: the model passes the calculation as
it would say it, and this works it out. "seventeen times twenty-four", "17 * 24" and "15% of 80" are all
read. Number words become digits, operator words become operators, and filler words ("what's",
"calculate", "please") are dropped. Anything else left over is a word this does not understand, and the
calculation is refused rather than guessed at: "5 or 6 times 2" is not one calculation.

The expression is parsed with `ast` and walked here, allowing only numbers, ``+ - * /``, powers, and
``sqrt``; it is never given to `eval`.
"""

import ast
import math
import operator
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


async def calculator(expression: str) -> dict[str, Any]:
    """The tool: ``expression`` worked out, said back as it was read; ``{"error": ...}`` when it cannot be."""
    try:
        done = calculate(expression)
    except CalculationError as error:
        return {"error": str(error)}
    return {"calculation": done.spoken_expression, "result": done.answer}


MAX_EXPONENT = 100  # "2 to the power of a million" is refused, not computed
MAX_MAGNITUDE = 1e15  # beyond this a spoken answer is no use

#: Phrases, longest first, as (words, expression, spoken).
OPERATORS = (
    (("to", "the", "power", "of"), "**", "to the power of"),
    (("square", "root", "of"), "sqrt", "the square root of"),
    (("multiplied", "by"), "*", "times"),
    (("divided", "by"), "/", "divided by"),
    (("percent", "of"), "/ 100 *", "percent of"),
    (("raised", "to"), "**", "to the power of"),
    (("added", "to"), "+", "plus"),
    (("times",), "*", "times"),
    (("x",), "*", "times"),
    (("over",), "/", "divided by"),
    (("plus",), "+", "plus"),
    (("minus",), "-", "minus"),
    (("negative",), "-", "negative"),
    (("percent",), "/ 100", "percent"),
    (("squared",), "** 2", "squared"),
    (("cubed",), "** 3", "cubed"),
    (("sqrt",), "sqrt", "the square root of"),
)
SYMBOLS = {
    "+": "plus",
    "-": "minus",
    "*": "times",
    "/": "divided by",
    "^": "to the power of",
    "(": "(",
    ")": ")",
}
#: "add 3 and 4", "subtract 3 from 10", "multiply 6 by 7", "divide 10 by 4": verb, joiner, and how the
#: two numbers combine.
COMMANDS = {
    "add": (("and", "to"), lambda a, b: (a, "+", b)),
    "subtract": (("from",), lambda a, b: (b, "-", a)),
    "take": (("from", "away"), lambda a, b: (b, "-", a)),
    "multiply": (("by", "and"), lambda a, b: (a, "*", b)),
    "divide": (("by",), lambda a, b: (a, "/", b)),
}
FILLER = frozenset(
    "what whats s is are was calculate compute work out how much many equal equals make makes please "  # noqa: SIM905
    "tell me the answer can you could would hey do does it i need know result give get "
    "figure solve of a an".split()
)
_TOKEN = re.compile(r"\d+(?:\.\d+)?|[a-z]+|[-+*/^()]")
_BINARY: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


class CalculationError(ValueError):
    """The request is not a calculation this can do; the message is said to the person."""


@dataclass(frozen=True)
class Calculation:
    expression: str  # as evaluated: "17 * 24"
    spoken_expression: str  # as said back: "17 times 24"
    value: float

    @property
    def answer(self) -> str:
        return format_number(self.value)

    @property
    def spoken(self) -> str:
        return f"{self.spoken_expression} is {self.answer}."


def calculate(request: str) -> Calculation:
    """The calculation ``request`` asks for; `CalculationError` when there is none to do."""
    words = _tokens(request)
    pieces = _command(words) or _pieces(words)
    if not any(expression not in "()" and not is_number(expression) for expression, _ in pieces):
        raise CalculationError("I didn't hear a calculation in that.")
    expression = " ".join(expression for expression, _ in pieces)
    spoken = " ".join(said for _, said in pieces if said).replace("( ", "(").replace(" )", ")")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as error:
        raise CalculationError("That calculation isn't complete.") from error
    value = _evaluate(tree.body)
    if abs(value) > MAX_MAGNITUDE:
        raise CalculationError("The answer is too large for me to say.")
    return Calculation(expression, spoken, value)


def _tokens(request: str) -> list[str]:
    text = request.lower().replace("’", "'").replace("'", "")
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)  # 1,000
    text = re.sub(r"(?<=[a-z])-(?=[a-z])", " ", text)  # twenty-four is a number, not a subtraction
    text = text.replace("×", "*").replace("÷", "/").replace("−", "-").replace("%", " percent ")
    text = text.replace("**", "^")  # a model writes powers as code does; people never said "star star"
    return _TOKEN.findall(text)


def _command(words: list[str]) -> list[tuple[str, str]] | None:
    """ "add 3 and 4" style requests, as pieces; None when ``words`` is not one."""
    content = [word for word in words if word not in FILLER or word in ("and", "to", "from", "by")]
    verbs = [index for index, word in enumerate(content) if word in COMMANDS]
    if len(verbs) != 1 or verbs[0] != 0:
        return None
    joiners, combine = COMMANDS[content[0]]
    for at in range(2, len(content)):
        if content[at] in joiners:
            first, second = _pieces(content[1:at]), _pieces(content[at + 1 :])
            if len(first) == 1 and len(second) == 1 and is_number(first[0][0]) and is_number(second[0][0]):
                a, symbol, b = combine(first[0][0], second[0][0])
                return [(a, a), (symbol, SYMBOLS[symbol]), (b, b)]
    return None


def _pieces(words: list[str]) -> list[tuple[str, str]]:
    """``words`` as (expression, spoken) pieces: numbers, operators, and brackets."""
    pieces: list[tuple[str, str]] = []
    at = 0
    while at < len(words):
        number, at_next = _number(words, at)
        if number is not None:
            pieces.append((number, number))
            at = at_next
            continue
        for phrase, expression, spoken in OPERATORS:
            if tuple(words[at : at + len(phrase)]) == phrase:
                pieces.append((expression, spoken))
                at += len(phrase)
                break
        else:
            word = words[at]
            if word in SYMBOLS:
                pieces.append(("**" if word == "^" else word, SYMBOLS[word]))
            elif word not in FILLER and word != "and":
                raise CalculationError(
                    f"I can add, subtract, multiply, divide, and work out percentages and powers, "
                    f"but I don't know what “{word}” means in a calculation."
                )
            at += 1
    return _square_roots(pieces)


def _square_roots(pieces: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """``sqrt`` takes the number after it, signed or not: "square root of 16" is ``sqrt(16)``."""
    joined: list[tuple[str, str]] = []
    at = 0
    while at < len(pieces):
        sign = "-" if pieces[at][0] == "sqrt" and pieces[at + 1 : at + 2] and pieces[at + 1][0] == "-" else ""
        number = pieces[at + 1 + bool(sign)][0] if at + 1 + bool(sign) < len(pieces) else ""
        if pieces[at][0] == "sqrt" and is_number(number):
            said = f"{pieces[at + 1][1]} {number}" if sign else number
            joined.append((f"sqrt({sign}{number})", f"the square root of {said}"))
            at += 2 + bool(sign)
        else:
            joined.append(pieces[at])
            at += 1
    return joined


def _number(words: list[str], at: int) -> tuple[str | None, int]:
    """The number spelled from ``words[at]`` on, as digits, and where it ends; None when there is none."""
    value, at = read_number(words, at)
    return (None if value is None else format_number(value)), at


def _evaluate(node: ast.AST) -> float:
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _evaluate(node.operand)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
        base, exponent = _evaluate(node.left), _evaluate(node.right)
        if abs(exponent) > MAX_EXPONENT:
            raise CalculationError("That power is too large for me to work out.")
        try:
            value = base**exponent
        except (OverflowError, ZeroDivisionError) as error:
            raise CalculationError("I can't work that power out.") from error
        if isinstance(value, complex):
            raise CalculationError("That answer isn't a real number.")
        return value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Div) and right == 0:
            raise CalculationError("I can't divide by zero.")
        return _BINARY[type(node.op)](left, right)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "sqrt"
        and len(node.args) == 1
        and not node.keywords
    ):
        value = _evaluate(node.args[0])
        if value < 0:
            raise CalculationError("A negative number has no real square root.")
        return math.sqrt(value)
    if isinstance(node, ast.Name) and node.id == "sqrt":
        raise CalculationError("That calculation isn't complete.")
    raise CalculationError("That isn't a calculation I can do.")


# Numbers as people say or type them: "twenty-four", "a hundred and five", "three point five", "1,000".
_UNIT_WORDS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen"
_UNIT_WORDS += " sixteen seventeen eighteen nineteen"
UNITS = {word: number for number, word in enumerate(_UNIT_WORDS.split())}
TENS = {
    word: 10 * number
    for number, word in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), start=2)  # noqa: SIM905
}
SCALES = {"thousand": 1_000, "million": 1_000_000, "billion": 1_000_000_000}


def format_number(value: float) -> str:
    """Whole numbers without a decimal point; others to six significant figures."""
    if math.isclose(value, round(value), abs_tol=1e-9):
        return str(round(value))
    return f"{value:.6g}"


def is_number(text: str) -> bool:
    return bool(re.fullmatch(r"\d+(?:\.\d+)?", text))


def read_number(words: list[str], at: int) -> tuple[float | None, int]:
    """The number spelled from ``words[at]`` on, and where it ends; None when there is none."""
    word = words[at]
    if is_number(word):
        value, at = float(word), at + 1
        if at < len(words) and words[at] in SCALES:
            value, at = value * SCALES[words[at]], at + 1
        return value, at
    follows = words[at + 1] if at + 1 < len(words) else ""
    if not (word in UNITS or word in TENS or (word == "a" and follows in ("hundred", *SCALES))):
        return None, at
    total = current = 0.0
    seen = False
    while at < len(words):
        word, follows = words[at], words[at + 1] if at + 1 < len(words) else ""
        if word in UNITS:
            current += UNITS[word]
        elif word in TENS:
            current += TENS[word]
        elif word == "a" and not seen:
            current = 1
        elif word == "hundred" and seen:
            current = (current or 1) * 100
        elif word in SCALES and seen:
            total, current = total + (current or 1) * SCALES[word], 0.0
        elif (
            word == "and"
            and seen
            and words[at - 1] in ("hundred", *SCALES)
            and (follows in UNITS or follows in TENS)
        ):
            pass  # "one hundred and five"
        elif word == "point" and seen and follows in UNITS:
            digits = ""
            while at + 1 < len(words) and words[at + 1] in UNITS and UNITS[words[at + 1]] < 10:
                at += 1
                digits += str(UNITS[words[at]])
            current += float(f"0.{digits}")
        else:
            break
        seen = True
        at += 1
    return total + current, at

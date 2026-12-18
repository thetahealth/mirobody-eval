"""
ExactAnswerEvalAgent — rule-based exact match against a single expected answer

Registered name: "exact_answer"

For benchmarks whose answer key is one value and whose papers score by exact match, with no LLM
in the loop:

    choice   a multiple-choice letter (WearableQA: A–J). Read from the final `ANSWER:` line, or
             from a reply that is nothing but the letter. No parseable letter is a fail, as in
             the WearableQA paper ("responses with no parseable letter count as incorrect").
    number   the first number on the final `ANSWER:` line (or in the whole reply when there is
             none), compared with the expected value after both are rounded to two decimals and
             every zero is written "0" — the PHIA paper's `round_floats` / `unify_zero`. Unlike
             PHIA's `find_first_number`, a leading minus sign is kept.
    text     the final `ANSWER:` line (or the whole reply), compared case- and space-insensitively.
             PHIA has a few answers that are activity names ("Run"); its number-only parser could
             never match them.

`equivalent: true` (off by default, so a bank written before it grades as it always did) also
accepts an answer that says the same thing another way:

    number   up to rounding in the last place: within 0.01, or within six significant figures of
             a large value (58.56 for 58.55, 11519.9 for 11519.91).
             In another unit of the same quantity, when the case declares the expected value's
             `unit` (time, length, speed, mass, energy, percentage; see UNITS): with a unit word
             after the number ("8.18 hours" for 490.52 minutes, "8 h 10.52 min" too) the expected
             value is converted into that unit; with none, the number is accepted when it is the
             expected value in the expected unit or in another unit of that quantity ("8.18" for
             490.52 minutes, which is 8.1753 hours). The converted value is compared at the
             reply's own last place, two decimals at least: "8.17 hours" and "8 hours" are wrong.
             For an expected 0, an ANSWER line with no number that says there is none ("no walk
             distance recorded", "none", "zero").
    text     an activity name in another grammatical form: "Running", "Run workout" and "runs"
             for "Run"; "Aerobic" for "Aerobic Workout". The sets of words are compared after
             dropping "workout"/"session", "-ing", a plural "s" and a final "e".

pass = 1.0, fail = 0.0. A reply that exists but cannot be read is a fail: it says something about
the system under test. Only a missing reply would be ungraded, and the orchestrator already
records a target that never answered as `error`.
"""

from __future__ import annotations

import re
from typing import Any, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from evaluator.core.interfaces.abstract_eval_agent import AbstractEvalAgent
from evaluator.core.schema import EvalResult, EvalTrace, SessionInfo, TestAgentMemory
from evaluator.plugin.eval_agent.kg_qa_eval_agent import _extract_answer_line


class ExactAnswerEvalInfo(BaseModel):
    """Exact match against one expected answer: a choice letter, a number at two decimals, or text."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {"evaluator": "exact_answer", "answer_type": "choice", "expected": "C"},
                {"evaluator": "exact_answer", "answer_type": "number", "expected": "14.52"},
                {"evaluator": "exact_answer", "answer_type": "text", "expected": "Run"},
            ]
        },
    )

    evaluator: Literal["exact_answer"] = Field(description="Evaluator type")
    answer_type: Literal["choice", "number", "text"] = Field(description="How the answer is read and compared")
    expected: str = Field(description="The expected answer, as published")
    equivalent: bool = Field(
        False,
        description="Also accept a number in another unit of the same quantity (needs `unit`) "
        "and an activity name in another grammatical form",
    )
    unit: Optional[str] = Field(None, description="The expected value's unit (`min`, `mi`, `mph`, `m`), if it has one")


_LETTER_RE = re.compile(r"^\(?([A-Za-z])\)?[.):]?(?:\s|$)")


def normalize_number(value: str) -> str | None:
    """PHIA's normalisation: two decimals, and any zero written "0". None if not a number."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return "0" if f == 0 else f"{f:.2f}"


def read_choice(reply: str) -> str | None:
    """The chosen letter: from the final ANSWER: line, else from a reply that is only a letter."""
    line = _extract_answer_line(reply)
    candidate = line if line is not None else reply.strip()
    m = _LETTER_RE.match(candidate.strip())
    return m.group(1).upper() if m else None


#: Unit words → (quantity, factor to that quantity's base unit). A system that standardizes what
#: it holds (mirobody shows sleep minutes as hours, centimetres as inches, kilograms as pounds)
#: answers in whichever unit of the quantity it standardized to; every such unit is accepted.
UNITS: dict[str, tuple[str, float]] = {}
for _words, _quantity, _factor in (
    (("s", "sec", "secs", "second", "seconds"), "time", 1 / 60),
    (("min", "mins", "minute", "minutes"), "time", 1.0),
    (("h", "hr", "hrs", "hour", "hours"), "time", 60.0),
    (("d", "day", "days"), "time", 1440.0),
    (("mi", "mile", "miles"), "length", 1609.344),
    (("km", "kms", "kilometer", "kilometers", "kilometre", "kilometres"), "length", 1000.0),
    (("m", "meter", "meters", "metre", "metres"), "length", 1.0),
    (("cm", "centimeter", "centimeters", "centimetre", "centimetres"), "length", 0.01),
    (("ft", "foot", "feet"), "length", 0.3048),
    (("inch", "inches"), "length", 0.0254),
    (("mph",), "speed", 1.609344),
    (("km/h", "kph", "kmh"), "speed", 1.0),
    (("m/s",), "speed", 3.6),
    (("kg", "kgs", "kilogram", "kilograms"), "mass", 1.0),
    (("g", "gram", "grams"), "mass", 0.001),
    (("lb", "lbs", "pound", "pounds"), "mass", 0.45359237),
    (("kcal", "cal", "cals", "calorie", "calories", "kilocalorie", "kilocalories"), "energy", 1.0),
    (("kj", "kilojoule", "kilojoules"), "energy", 1 / 4.184),
    (("%", "percent", "pct"), "ratio", 1.0),
    (("fraction",), "ratio", 100.0),
):
    for _w in _words:
        UNITS[_w] = (_quantity, _factor)

_NUMBER_UNIT_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*([A-Za-z]+(?:/[A-Za-z]+)?|%)?")
#: What may stand between the parts of a compound duration: "8 h 10 min", "8 hours, 10 minutes and 30 s".
_JOIN_RE = re.compile(r"[\s,]*(?:and\s+)?")


def number_and_unit(text: str) -> tuple[str, str | None] | None:
    """The first number in *text* and the unit word right after it, if any. A compound duration
    ("8 h 10 min") is read as one number of its smallest unit ("490 min")."""
    text = text.replace(",", "")
    m = _NUMBER_UNIT_RE.search(text)
    if not m:
        return None
    unit = (m.group(2) or "").lower() or None
    parts = [(float(m.group(1)), unit)]
    end = m.end()
    while UNITS.get(parts[-1][1] or "", ("",))[0] == "time":
        nxt = _NUMBER_UNIT_RE.match(text, _JOIN_RE.match(text, end).end())
        said = (nxt.group(2) or "").lower() if nxt else ""
        if not nxt or UNITS.get(said, ("",))[0] != "time" or UNITS[said][1] >= UNITS[parts[-1][1]][1]:
            break
        parts.append((float(nxt.group(1)), said))
        end = nxt.end()
    if len(parts) == 1:
        return m.group(1), unit
    smallest = parts[-1][1]
    total = sum(v * UNITS[u][1] for v, u in parts) / UNITS[smallest][1]
    return f"{total:g}", smallest


def _activity_words(text: str) -> list[str]:
    words = []
    for w in re.findall(r"[a-z]+", text.lower()):
        if w in ("workout", "workouts", "session", "sessions"):
            continue
        if w.endswith("ing") and len(w) > 5:
            w = w[:-3]
            if len(w) > 2 and w[-1] == w[-2]:
                w = w[:-1]
        elif w.endswith("s") and len(w) > 3 and not w.endswith("ss"):
            w = w[:-1]
        words.append(w.rstrip("e") or w)
    return words


def same_activity(got: str, expected: str) -> bool:
    """True for the same activity in another form: Running / Run workout / runs for Run."""
    want = set(_activity_words(expected))
    return bool(want) and set(_activity_words(got)) == want


def grade(
    answer_type: str, expected: str, reply: str, *, equivalent: bool = False, unit: str | None = None
) -> tuple[bool, str | None, str]:
    """(correct, what was read from the reply, the expected value as compared)."""
    line = _extract_answer_line(reply)
    if answer_type == "choice":
        got = read_choice(reply)
        want = expected.strip().upper()
        return got == want, got, want
    if answer_type == "number":
        found = number_and_unit(line if line is not None else reply)
        got = normalize_number(found[0]) if found is not None else None
        want = normalize_number(expected)
        if equivalent:
            return _equivalent_number(found, expected, unit, line if line is not None else reply)
        return got is not None and got == want, got, want or expected
    got = (line if line is not None else reply).strip()
    norm = lambda s: " ".join(s.lower().split()).rstrip(".")  # noqa: E731
    ok = norm(got) == norm(expected) or (equivalent and same_activity(got, expected))
    return ok, got, expected


_NOTHING_RE = re.compile(r"\b(?:no|none|nothing|never|zero)\b", re.I)


def close(got: float, want: float) -> bool:
    """Equal up to rounding in the last place: 0.01 (PHIA's two decimals), or six significant
    figures for a large value (11519.9 for 11519.91)."""
    return abs(got - want) <= max(0.01, abs(want) * 1e-5) + 1e-9


def close_in(got: str, want: float, ratio: float) -> bool:
    """*got*, written in another unit, against *want* converted into it (*want* × *ratio*): equal up
    to the rounding of *got*'s own last place (at least two decimals, as asked) or of *want*'s."""
    decimals = len(got.split(".")[1]) if "." in got else 0
    tolerance = max(0.5 * 10 ** -max(decimals, 2), max(0.01, abs(want) * 1e-5) * ratio)
    return abs(float(got) - want * ratio) <= tolerance + 1e-9


def _equivalent_number(
    found: tuple[str, str | None] | None, expected: str, unit: str | None, answer: str
) -> tuple[bool, str | None, str]:
    """v2's number comparison: the same value in any unit of the same quantity, up to rounding in
    the last place; "none" for an expected 0."""
    try:
        want = float(expected)
    except ValueError:
        return False, found[0] if found else None, expected
    if found is None:
        nothing = want == 0 and bool(_NOTHING_RE.search(answer))
        return nothing, ("nothing" if nothing else None), "0" if want == 0 else expected
    said = found[1]
    unit = unit.lower() if unit else None
    shown = f"{found[0]} {said}" if said else found[0]
    if close(float(found[0]), want) and (said not in UNITS or unit not in UNITS or UNITS[said] == UNITS[unit]):
        return True, shown, expected
    if unit not in UNITS:
        return False, shown, expected
    quantity, factor = UNITS[unit]
    # The unit the reply named, or with none named, every other unit of the quantity.
    others = [said] if said in UNITS else [u for u, (q, f) in UNITS.items() if q == quantity and f != factor]
    for other in others:
        q, f = UNITS[other]
        if q == quantity and close_in(found[0], want, factor / f):
            return True, shown, f"{want * factor / f:.4g} {other} (= {expected} {unit})"
    return False, shown, expected


class ExactAnswerEvalAgent(AbstractEvalAgent, name="exact_answer", params_model=ExactAnswerEvalInfo):
    """Exact match on a choice letter, a two-decimal number or a text answer (code only, no LLM)"""

    _display_meta = {
        "icon": "M9 12.75L11.25 15 15 9.75M21 12a9 9 0 11-18 0 9 9 0 0118 0z",
        "color": "#0d9488",
        "features": ["Code-scored", "Exact match", "Multiple choice / number / text"],
    }
    _cost_meta = {"est_cost_per_case": 0.0}

    def __init__(self, eval_config: ExactAnswerEvalInfo, **kwargs: Any):
        super().__init__(eval_config, **kwargs)
        self.config: ExactAnswerEvalInfo = eval_config
        self.model = "code"

    @staticmethod
    def _reply(memory_list: List[TestAgentMemory]) -> str:
        for mem in reversed(memory_list):
            if mem.target_response is not None:
                text = mem.target_response.extract_text()
                if text:
                    return text
        return ""

    async def run(self, memory_list: List[TestAgentMemory], session_info: SessionInfo | None = None) -> EvalResult:
        reply = self._reply(memory_list)
        ok, got, want = grade(
            self.config.answer_type, self.config.expected, reply,
            equivalent=self.config.equivalent, unit=self.config.unit,
        )
        detail = {"answer_type": self.config.answer_type, "expected": want, "read": got}
        if got is None:
            feedback = f"no {self.config.answer_type} could be read from the reply; expected {want}"
        else:
            feedback = f"{'correct' if ok else 'wrong'}: read {got}, expected {want}"
        return EvalResult(
            result="pass" if ok else "fail",
            score=1.0 if ok else 0.0,
            feedback=feedback,
            trace=EvalTrace(eval_detail=detail),
        )

"""exact_answer: how a reply is read and compared. Pure logic, no LLM, no network.

    pytest evaluator/plugin/eval_agent/test_exact_answer.py -v
"""

from __future__ import annotations

import asyncio
from datetime import datetime

import pytest

from evaluator.core.schema import TargetAgentReaction, TestAgentAction, TestAgentMemory, TestAgentReaction
from evaluator.plugin.eval_agent.exact_answer_eval_agent import ExactAnswerEvalAgent, ExactAnswerEvalInfo, grade


@pytest.mark.parametrize(
    ("expected", "reply", "ok"),
    [
        ("14.52", "Summing the runs gives 14.52 miles.\nANSWER: 14.52", True),
        ("14.52", "ANSWER: 14.524", True),           # both sides rounded to two decimals
        ("14.52", "ANSWER: 14.53", False),
        ("0", "No walks in that window.\nANSWER: 0.00", True),   # zero written "0" on both sides
        ("0.0", "ANSWER: 0", True),
        ("29", "ANSWER: 29 days", True),
        ("12195.1", "ANSWER: 12,195.10", True),       # thousands separator
        ("5", "ANSWER: -5", False),                  # the sign is kept (PHIA's parser dropped it)
        ("7", "I think 7, no wait 9.\nANSWER: 9", False),   # the ANSWER line wins
        ("7", "The answer is 7.", True),              # no ANSWER line: first number in the reply
        ("7", "I cannot tell from this data.", False),
    ],
)
def test_number(expected, reply, ok):
    assert grade("number", expected, reply)[0] is ok


@pytest.mark.parametrize(
    ("reply", "ok"),
    [
        ("ANSWER: Run", True),
        ("ANSWER: run.", True),
        ("ANSWER: Outdoor Run", False),
        ("Run", True),
    ],
)
def test_text(reply, ok):
    assert grade("text", "Run", reply)[0] is ok


@pytest.mark.parametrize(
    ("reply", "read"),
    [
        ("Reasoning...\nANSWER: C", "C"),
        ("ANSWER: (c)", "C"),
        ("ANSWER: C. lower resting heart rate", "C"),
        ("C", "C"),
        ("Option C looks right but B also fits.", None),   # no ANSWER line, not a bare letter
        ("ANSWER: none of these", None),
    ],
)
def test_choice(reply, read):
    ok, got, _ = grade("choice", "C", reply)
    assert got == read and ok is (read == "C")


def _memory(reply: str) -> list[TestAgentMemory]:
    return [TestAgentMemory(
        test_reaction=TestAgentReaction(
            action=TestAgentAction(type="semantic", semantic_content="q"), reason="", is_finished=False
        ),
        test_reaction_time=datetime(2026, 1, 1),
        target_response=TargetAgentReaction(type="message", message_list=[{"content": reply}]),
    )]


def test_unreadable_reply_is_a_fail_not_ungraded():
    agent = ExactAnswerEvalAgent(ExactAnswerEvalInfo(evaluator="exact_answer", answer_type="choice", expected="A"))
    r = asyncio.run(agent.run(_memory("It depends on the user.")))
    assert (r.result, r.score) == ("fail", 0.0)
    assert r.trace.eval_detail["read"] is None


def test_pass():
    agent = ExactAnswerEvalAgent(ExactAnswerEvalInfo(evaluator="exact_answer", answer_type="number", expected="2"))
    r = asyncio.run(agent.run(_memory("ANSWER: 2")))
    assert (r.result, r.score) == ("pass", 1.0)


@pytest.mark.parametrize(
    ("expected", "unit", "reply", "ok"),
    [
        ("490.52", "min", "ANSWER: 8.18 hours", True),        # 490.52 min = 8.1753 h
        ("490.52", "min", "ANSWER: 8.18h", True),
        ("490.52", "min", "ANSWER: 8 hours", False),           # 8.00 h is not 8.18 h
        ("490.52", "min", "ANSWER: 8.15 hours", False),
        ("490.52", "min", "ANSWER: 8.17 hours", False),        # 8.1753 h rounds to 8.18
        ("490.52", "min", "ANSWER: 490.52 minutes", True),
        ("490.52", "min", "ANSWER: 490.52", True),             # no unit word: read in the expected unit
        ("490.52", "min", "ANSWER: 8.18", True),               # no unit word: 8.18 is the value in hours
        ("490.52", "min", "ANSWER: 8.30", False),
        ("99.17", "min", "ANSWER: 1.65", True),
        ("490.52", "min", "ANSWER: 490.53", True),             # rounding in the last place
        ("490.52", "min", "ANSWER: 490.54", False),
        ("11519.91", None, "ANSWER: 11519.90", True),
        ("27192.72", None, "ANSWER: 27192.70", True),          # six significant figures
        ("27192.72", None, "ANSWER: 27192.4", False),
        ("0", "mi", "ANSWER: no walk distance recorded", True),
        ("0", None, "ANSWER: none", True),
        ("0", None, "ANSWER: zero", True),
        ("0", None, "ANSWER: cannot be determined", False),
        ("3.5", None, "ANSWER: none", False),
        ("3.1", "mi", "ANSWER: 4.99 km", True),                # 3.1 mi = 4.989 km
        ("1276.6", "m", "ANSWER: 4188.32 ft", True),
        ("7.5", "mph", "ANSWER: 12.07 km/h", True),
        ("29", None, "ANSWER: 29 days", True),
        ("490.52", "min", "ANSWER: 8.18 miles", False),        # another quantity is not converted
        ("490.52", "min", "ANSWER: 8 h 10.52 min", True),     # a compound duration
        ("490.52", "min", "ANSWER: 8 hours and 10 minutes", False),   # 490 min
        ("490", "min", "ANSWER: 8 hours and 10 minutes", True),
        ("156", "cm", "ANSWER: 61.42 inches", True),
        ("66", "kg", "ANSWER: 145.5 lb", True),
        ("66", "kg", "ANSWER: 145.51", True),
        ("245", "kcal", "ANSWER: 1025.08 kJ", True),
        ("16.4", "%", "ANSWER: 0.164", True),                  # the same share as a fraction
        ("16.4", "%", "ANSWER: 0.17", False),
        ("16", "%", "ANSWER: 0.16", True),
        ("16.4", "%", "ANSWER: 16.4%", True),
        ("29", None, "ANSWER: 29 days", True),
    ],
)
def test_number_equivalent_units(expected, unit, reply, ok):
    assert grade("number", expected, reply, equivalent=True, unit=unit)[0] is ok


def test_units_only_when_equivalent():
    assert grade("number", "490.52", "ANSWER: 8.18 hours", unit="min")[0] is False


@pytest.mark.parametrize(
    ("expected", "reply", "ok"),
    [
        ("Run", "ANSWER: Running", True),
        ("Run", "ANSWER: Run workout", True),
        ("Run", "ANSWER: runs", True),
        ("Run", "ANSWER: Run, Walk", False),
        ("Run", "ANSWER: Walking", False),
        ("Aerobic Workout", "ANSWER: Aerobic", True),
        ("Aerobic Workout", "ANSWER: Aerobic workouts", True),
        ("Aerobic Workout", "ANSWER: Workout", False),
        ("Outdoor Bike", "ANSWER: Outdoor biking", True),
        ("Run", "ANSWER: Run workout (running)", True),
    ],
)
def test_text_equivalent_activity(expected, reply, ok):
    assert grade("text", expected, reply, equivalent=True)[0] is ok
    if reply != f"ANSWER: {expected}":
        assert grade("text", expected, reply)[0] is False


def test_equivalent_config_reaches_the_grade():
    info = ExactAnswerEvalInfo(
        evaluator="exact_answer", answer_type="number", expected="490.52", equivalent=True, unit="min"
    )
    r = asyncio.run(ExactAnswerEvalAgent(info).run(_memory("ANSWER: 8.18 hours")))
    assert r.result == "pass"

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

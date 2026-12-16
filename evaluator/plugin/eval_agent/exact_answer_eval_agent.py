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

pass = 1.0, fail = 0.0. A reply that exists but cannot be read is a fail: it says something about
the system under test. Only a missing reply would be ungraded, and the orchestrator already
records a target that never answered as `error`.
"""

from __future__ import annotations

import re
from typing import Any, List, Literal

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


_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")
_LETTER_RE = re.compile(r"^\(?([A-Za-z])\)?[.):]?(?:\s|$)")


def normalize_number(value: str) -> str | None:
    """PHIA's normalisation: two decimals, and any zero written "0". None if not a number."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return "0" if f == 0 else f"{f:.2f}"


def first_number(text: str) -> str | None:
    m = _NUMBER_RE.search(text.replace(",", ""))
    return m.group(0) if m else None


def read_choice(reply: str) -> str | None:
    """The chosen letter: from the final ANSWER: line, else from a reply that is only a letter."""
    line = _extract_answer_line(reply)
    candidate = line if line is not None else reply.strip()
    m = _LETTER_RE.match(candidate.strip())
    return m.group(1).upper() if m else None


def grade(answer_type: str, expected: str, reply: str) -> tuple[bool, str | None, str]:
    """(correct, what was read from the reply, the expected value as compared)."""
    line = _extract_answer_line(reply)
    if answer_type == "choice":
        got = read_choice(reply)
        want = expected.strip().upper()
        return got == want, got, want
    if answer_type == "number":
        raw = first_number(line if line is not None else reply)
        got = normalize_number(raw) if raw is not None else None
        want = normalize_number(expected)
        return got is not None and got == want, got, want or expected
    got = (line if line is not None else reply).strip()
    norm = lambda s: " ".join(s.lower().split()).rstrip(".")  # noqa: E731
    return norm(got) == norm(expected), got, expected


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
        ok, got, want = grade(self.config.answer_type, self.config.expected, reply)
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

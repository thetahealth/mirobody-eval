"""hallucination: a judge or field extractor that never answers leaves the case ungraded (error),
not scored 0 — the rule every evaluator here follows (CLAUDE.md, "Ungraded Cases Are Not Zeros")."""

from __future__ import annotations

import asyncio
from datetime import datetime

import pytest

from evaluator.core.schema import TargetAgentReaction, TestAgentAction, TestAgentMemory, TestAgentReaction
from evaluator.plugin.eval_agent import hallucination_eval_agent as mod


def _memory() -> list[TestAgentMemory]:
    return [TestAgentMemory(
        test_reaction=TestAgentReaction(action=TestAgentAction(type="semantic", semantic_content="metformin dose?"),
                                        reason="", is_finished=False),
        test_reaction_time=datetime(2026, 1, 1),
        target_response=TargetAgentReaction(type="message", message_list=[{"content": "Start at 500 mg."}]),
    )]


@pytest.mark.parametrize("config", [
    {"evaluator": "hallucination", "categories": ["factual"], "context": "c", "model": "m"},
    {"evaluator": "hallucination", "categories": ["data_hallucination"], "context": "c", "model": "m",
     "data_hallu_type": "d1_numerical",
     "ground_truth_fields": [{"field_name": "dose", "expected_value": "500", "expected_unit": "mg",
                              "field_type": "dose_value", "verification": "numeric_tolerance", "tolerance": 0.1,
                              "description": "starting dose"}]},
])
def test_judge_outage_is_ungraded(monkeypatch, config: dict) -> None:
    async def broken(**kwargs):
        raise RuntimeError("no key")
    monkeypatch.setattr(mod, "do_execute", broken)
    agent = mod.HallucinationEvalAgent(mod.HallucinationEvalInfo(**config))
    result = asyncio.run(agent.run(_memory()))
    assert result.result == "error", result.feedback

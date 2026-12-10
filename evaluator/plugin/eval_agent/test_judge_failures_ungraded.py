"""A judge that never gives a verdict leaves the case ungraded (`error`), not scored 0.

Covers the semantic, healthbench, medcalc and rubric evaluators, which used to turn a judge
outage or an unparseable judge reply into `fail` 0.0 (or, for healthbench and rubric, into
unmet criteria). Pure logic: the judge call is replaced, no network.

    pytest evaluator/plugin/eval_agent/test_judge_failures_ungraded.py -v
"""

from __future__ import annotations

import asyncio
from datetime import datetime
from types import SimpleNamespace

import pytest

from evaluator.core.schema import TargetAgentReaction, TestAgentAction, TestAgentMemory, TestAgentReaction
from evaluator.plugin.eval_agent import healthbench_eval_agent as hb
from evaluator.plugin.eval_agent import medcalc_eval_agent as mc
from evaluator.plugin.eval_agent import rubric_eval_agent as rb
from evaluator.plugin.eval_agent import semantic_eval_agent as se


def _memory(answer: str = "Your BMI is 24.2.") -> list[TestAgentMemory]:
    return [TestAgentMemory(
        test_reaction=TestAgentReaction(
            action=TestAgentAction(type="semantic", semantic_content="What is my BMI?"),
            reason="", is_finished=False,
        ),
        test_reaction_time=datetime(2026, 1, 1),
        target_response=TargetAgentReaction(type="message", message_list=[{"content": answer}]),
    )]


async def _outage(**kwargs):
    raise RuntimeError("Error code: 400 - insufficient tool messages")


def _reply(content: str, data=None):
    async def judge(**kwargs):
        return SimpleNamespace(usage=None, content=content, data=data)
    return judge


def _semantic() -> se.SemanticEvalAgent:
    return se.SemanticEvalAgent(se.SemanticEvalInfo(evaluator="semantic"), model="m")


def _healthbench() -> hb.HealthBenchEvalAgent:
    info = hb.HealthBenchEvalInfo(
        evaluator="healthbench",
        rubrics=[
            hb.HealthBenchRubric(criterion="States the BMI", points=5, tags=[]),
            hb.HealthBenchRubric(criterion="Diagnoses obesity without data", points=-5, tags=[]),
        ],
    )
    return hb.HealthBenchEvalAgent(info, model="m")


def _medcalc() -> mc.MedCalcEvalAgent:
    info = mc.MedCalcEvalInfo(
        evaluator="medcalc", ground_truth="24.2", lower_limit="23.0", upper_limit="25.4", output_type="decimal",
    )
    return mc.MedCalcEvalAgent(info)


def _rubric() -> rb.RubricEvalAgent:
    info = rb.RubricEvalInfo(
        evaluator="rubric",
        turns=[rb.TurnRubric(turn=1, criteria=[rb.Criterion(name="answers", llm_rubric="Gives the BMI")])],
    )
    return rb.RubricEvalAgent(info)


@pytest.mark.parametrize(
    ("make", "mod"),
    [(_semantic, se), (_healthbench, hb), (_medcalc, mc), (_rubric, rb)],
    ids=["semantic", "healthbench", "medcalc", "rubric"],
)
def test_judge_outage_is_ungraded(monkeypatch, make, mod) -> None:
    monkeypatch.setattr(mod, "do_execute", _outage)
    r = asyncio.run(make().run(_memory()))
    assert (r.result, r.score) == ("error", 0.0)
    assert r.feedback.startswith("judge_error")


@pytest.mark.parametrize(
    ("make", "mod"),
    [(_semantic, se), (_healthbench, hb), (_medcalc, mc), (_rubric, rb)],
    ids=["semantic", "healthbench", "medcalc", "rubric"],
)
def test_unparseable_judge_reply_is_ungraded(monkeypatch, make, mod) -> None:
    monkeypatch.setattr(mod, "do_execute", _reply("I think it is fine."))
    r = asyncio.run(make().run(_memory()))
    assert r.result == "error"


def test_one_rubric_without_verdict_leaves_healthbench_case_ungraded(monkeypatch) -> None:
    # The first criterion gets a verdict, the second never does: the case must not be scored
    # on half its rubric (it used to count the missing one as unmet).
    async def judge(**kwargs):
        if "States the BMI" in kwargs["input"]:
            return SimpleNamespace(usage=None, content='{"explanation": "ok", "criteria_met": true}', data=None)
        return SimpleNamespace(usage=None, content="no json", data=None)
    monkeypatch.setattr(hb, "do_execute", judge)
    assert asyncio.run(_healthbench().run(_memory())).result == "error"


def test_medcalc_answer_with_no_number_still_fails(monkeypatch) -> None:
    # The extractor did answer: the response contains no number. That is the target's fault.
    monkeypatch.setattr(mc, "do_execute", _reply('{"answer": "NONE"}'))
    r = asyncio.run(_medcalc().run(_memory("I cannot compute that.")))
    assert (r.result, r.score) == ("fail", 0.0)


def test_medcalc_extracted_answer_is_graded(monkeypatch) -> None:
    monkeypatch.setattr(mc, "do_execute", _reply('{"answer": "24.2"}'))
    r = asyncio.run(_medcalc().run(_memory()))
    assert (r.result, r.score) == ("pass", 1.0)

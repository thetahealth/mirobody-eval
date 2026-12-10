"""medtempo: the adapter hands the harness's chat to do_execute unchanged and reports truncation;
a failed run scores 0 on medication F1 with the quality readings left out; no truth means ungraded."""

from __future__ import annotations

import asyncio
from datetime import datetime
from types import SimpleNamespace

from evaluator.core.schema import TargetAgentReaction, TestAgentAction, TestAgentMemory, TestAgentReaction
from evaluator.plugin.eval_agent import medtempo_eval_agent as ev
from evaluator.plugin.target_agent import medtempo_target_agent as tg
from evaluator.vendor.medtempo.llm import LLMRequest, Message


def test_gateway_maps_the_chat_and_flags_truncation(monkeypatch) -> None:
    seen = {}

    async def fake(**kwargs):
        seen.update(kwargs)
        return SimpleNamespace(content='{"action": "submit"}', usage={}, finish_reason="length")

    monkeypatch.setattr(tg, "do_execute", fake)

    async def go():
        gw = tg._Gateway(asyncio.get_running_loop())
        req = LLMRequest(model="m", max_tokens=10, temperature=0.0, reasoning_effort="high", messages=(
            Message("system", "S"), Message("user", "u1"), Message("assistant", "a1"), Message("user", "u2")))
        return await asyncio.to_thread(gw.complete, req)

    resp = asyncio.run(go())
    assert resp.truncated and resp.text == '{"action": "submit"}'
    assert seen["system_prompt"] == "S" and seen["input"] == "u2" and seen["thinking_level"] == "high"
    assert [(m.role, m.content) for m in seen["history_messages"]] == [("user", "u1"), ("assistant", "a1")]
    assert seen["temperature"] == 0.0 and seen["max_tokens"] == 10


def _memory(outcome: dict) -> list[TestAgentMemory]:
    return [TestAgentMemory(
        test_reaction=TestAgentReaction(action=TestAgentAction(type="semantic", semantic_content="run"),
                                        reason="", is_finished=False),
        test_reaction_time=datetime(2026, 1, 1),
        target_response=TargetAgentReaction(type="custom", custom_content=outcome),
    )]


def test_failed_run_scores_zero_f1_and_drops_quality_readings() -> None:
    assert ev.item_metrics({"failed": True}, gold=None, resolve=None) == {
        "med_f1": 0.0, "semr": None, "overstop": None, "stop_recall": None, "failure": 0.0}


def test_no_truth_on_disk_is_ungraded(monkeypatch) -> None:
    import evaluator.utils.medtempo_bank as bank

    monkeypatch.setattr(bank, "load_gold", lambda b, i: None)
    agent = ev.MedtempoEvalAgent(ev.MedtempoEvalInfo(evaluator="medtempo", item="1_2"))
    assert asyncio.run(agent.run(_memory({"failed": True}))).result == "error"

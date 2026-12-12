"""api_result_to_eval_items must keep item.history on TestCase.history, not duplicate it into memory_list.

Pure logic: no LLM, no network.

    pytest evaluator/core/test_eval_only_history.py -v

In live runs (`orchestrator.do_single_test`), `test_agent.memory_list` holds only the evaluated
turns while `test_case.history` carries pre-existing `item.history`. `api_result_to_eval_items`
prepended `item.history` into `memory_list` AND set `test_case.history = item.history`, so:
  - HealthBench / Hallucination / DialogueQuality built conversations with history repeated twice
  - KgQaEvalAgent concatenated planted-memory assistant turns from `eslbench_distractor` history
    into the evaluated model's reply.
"""

from __future__ import annotations

import json
from pathlib import Path

import evaluator.plugin.eval_agent  # noqa: F401
import evaluator.plugin.target_agent  # noqa: F401
import evaluator.plugin.test_agent  # noqa: F401
from evaluator.core.bench_schema import ApiCallResult, BenchItem, api_result_to_eval_items
from evaluator.plugin.eval_agent.dialogue_quality_eval_agent import DialogueQualityEvalAgent
from evaluator.plugin.eval_agent.hallucination_eval_agent import HallucinationEvalAgent
from evaluator.plugin.eval_agent.healthbench_eval_agent import HealthBenchEvalAgent
from evaluator.plugin.eval_agent.kg_qa_eval_agent import KgQaEvalAgent

_DATA = Path(__file__).resolve().parents[2] / "benchmark" / "data"


def _first_item_with_history(rel_path: str) -> BenchItem:
    for line in (_DATA / rel_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        if raw.get("history"):
            return BenchItem(**raw)
    raise AssertionError(f"no item with history in {rel_path}")


def test_healthbench_eval_only_does_not_duplicate_history():
    item = _first_item_with_history("healthbench/sample.jsonl")
    answer = "Consider seeing a doctor promptly."

    tc, memory_list = api_result_to_eval_items([ApiCallResult(id=item.id, answer=answer)], [item])[0]
    convo = HealthBenchEvalAgent._build_conversation(memory_list, tc.history)

    expected = [
        *item.history,
        {"role": "user", "content": item.user.strict_inputs[-1]},
        {"role": "assistant", "content": answer},
    ]
    assert len(memory_list) == 1
    assert convo == expected


def test_distractor_planted_memory_does_not_leak_into_kg_qa_response():
    item = _first_item_with_history("eslbench_distractor/distractor-behavioral-20260723.jsonl")
    planted_assistant = next(m["content"] for m in item.history if m["role"] == "assistant")
    answer = "That event does not exist in your records."

    tc, memory_list = api_result_to_eval_items([ApiCallResult(id=item.id, answer=answer)], [item])[0]
    extracted = KgQaEvalAgent._extract_response(memory_list)

    assert len(tc.history) == len(item.history)
    assert extracted == answer
    assert planted_assistant not in extracted


def test_hallucination_and_dialogue_quality_do_not_duplicate_history():
    history = [
        {"role": "user", "content": "Prior question"},
        {"role": "assistant", "content": "Prior reply"},
    ]
    item = BenchItem(
        id="hist_case",
        title="Multi-turn case",
        user={"type": "manual", "strict_inputs": ["Follow-up question"]},
        eval={"evaluator": "hallucination", "categories": ["factual"]},
        history=history,
    )
    tc, memory_list = api_result_to_eval_items([ApiCallResult(id="hist_case", answer="Follow-up answer")], [item])[0]

    convo = HallucinationEvalAgent._build_conversation(memory_list, tc.history)
    assert convo == [
        *history,
        {"role": "user", "content": "Follow-up question"},
        {"role": "assistant", "content": "Follow-up answer"},
    ]

    formatted = DialogueQualityEvalAgent._format_dialogue(memory_list, tc.history)
    assert formatted.count("Prior question") == 1
    assert formatted.count("Prior reply") == 1
    assert "Follow-up answer" in formatted

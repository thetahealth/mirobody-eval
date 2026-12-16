"""Boolean ground truths encoded as 1.0 / 0.0 or Python bool must not be inverted.

Pure logic: no LLM, no network.

    pytest evaluator/plugin/eval_agent/test_kg_qa_boolean.py -v

In benchmark/data/eslbench/full-20260512-with-answers.jsonl, 5 true boolean questions store
`expected_value: 1.0` alongside `source_data.answer: true`. Pydantic also coerces JSON `true` to
`int(1)` via `Union[str, int, float, ...]`. `_eval_boolean` checked `str(expected_value)` only
against text tokens ("true", "yes", ...), so `1.0`, `1` and `True` all evaluated to `False`.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evaluator.plugin.eval_agent.kg_qa_eval_agent import KgQaEvalAgent, KgQaEvalInfo

_ESLBENCH_DIR = Path(__file__).resolve().parents[3] / "benchmark" / "data" / "eslbench"


@pytest.mark.parametrize(
    ("expected_value", "expected_bool"),
    [
        (True, True),
        (False, False),
        (1, True),
        (0, False),
        (1.0, True),
        (0.0, False),
        ("1", True),
        ("0", False),
        ("1.0", True),
        ("0.0", False),
        ("true", True),
        ("false", False),
        ("yes", True),
        ("no", False),
        ("是", True),
        ("否", False),
    ],
)
def test_eval_boolean_parses_numeric_and_bool_expected_values(expected_value, expected_bool):
    cfg = KgQaEvalInfo(evaluator="kg_qa", answer_type="boolean", expected_value=expected_value)
    agent = KgQaEvalAgent(cfg)

    yes_score, yes_detail = agent._eval_boolean("ANSWER: yes")
    no_score, no_detail = agent._eval_boolean("ANSWER: no")

    assert yes_score == (1.0 if expected_bool else 0.0), yes_detail
    assert no_score == (0.0 if expected_bool else 1.0), no_detail


def test_shipped_eslbench_boolean_cases_match_source_data_truth():
    checked = 0
    mismatches = []
    for path in sorted(_ESLBENCH_DIR.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            ev = item.get("eval") or {}
            if ev.get("evaluator") != "kg_qa" or ev.get("answer_type") != "boolean":
                continue
            sd = ev.get("source_data") or {}
            if not isinstance(sd.get("answer"), bool):
                continue
            checked += 1
            truth = sd["answer"]
            agent = KgQaEvalAgent(KgQaEvalInfo(**ev))
            yes_score, detail = agent._eval_boolean("ANSWER: yes")
            if yes_score != (1.0 if truth else 0.0):
                mismatches.append((path.name, item["id"], ev["expected_value"], truth, detail))

    assert checked >= 10
    assert mismatches == []

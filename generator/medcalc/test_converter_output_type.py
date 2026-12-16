"""The comparison type follows the Calculator ID, the way MedCalc-Bench's own evaluate.py picks it.

Pure logic: no LLM, no network.

    pytest generator/medcalc/test_converter_output_type.py -v

The CSV's Output Type column says "integer" for Wells' PE (8), Steroid Conversion (24) and MME (49),
whose answers are decimals such as 1.5 or 38.6425, and "decimal" for Wells' DVT (16). The converter
trusted that column and dropped the limits, so a target giving the exact reference answer failed
("Integer match: 39 != 38") on 18 of the 1,100 shipped cases.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evaluator.plugin.eval_agent.medcalc_eval_agent import MedCalcEvalAgent, MedCalcEvalInfo
from generator.medcalc.converter import _convert_single

_DATA = Path(__file__).resolve().parents[2] / "benchmark" / "data" / "medcalc"


def _row(calc_id: int, output_type: str, gt: str, lower: str, upper: str) -> dict[str, str]:
    return {
        "Row Number": "1",
        "Calculator ID": str(calc_id),
        "Calculator Name": "x",
        "Category": "risk",
        "Output Type": output_type,
        "Patient Note": "note",
        "Question": "question",
        "Ground Truth Answer": gt,
        "Lower Limit": lower,
        "Upper Limit": upper,
    }


@pytest.mark.parametrize(
    ("calc_id", "csv_type", "gt", "lower", "upper", "expected"),
    [
        (8, "integer", "1.5", "1.5", "1.5", "decimal"),
        (24, "integer", "38.6425", "36.71038", "40.57463", "decimal"),
        (49, "integer", "207.8", "197.41", "218.19", "decimal"),
        (16, "decimal", "3", "3", "3", "integer"),
        (2, "decimal", "25.2381", "23.97619", "26.50001", "decimal"),
        (4, "integer", "3", "3", "3", "integer"),
    ],
)
def test_output_type_follows_calculator_id(calc_id, csv_type, gt, lower, upper, expected):
    item = _convert_single(_row(calc_id, csv_type, gt, lower, upper), 0)
    assert item["eval"]["output_type"] == expected
    if expected == "decimal":
        assert (item["eval"]["lower_limit"], item["eval"]["upper_limit"]) == (lower, upper)


@pytest.mark.parametrize("dataset", ["full", "sample"])
def test_every_shipped_case_accepts_its_own_ground_truth(dataset):
    failures = []
    for line in (_DATA / f"{dataset}.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        case = json.loads(line)
        cfg = MedCalcEvalInfo(**case["eval"])
        ok, detail = MedCalcEvalAgent(cfg)._match_answer(cfg.ground_truth)
        if not ok:
            failures.append((case["id"], detail))
    assert failures == []


def test_wells_pe_half_point_is_not_truncated():
    cfg = MedCalcEvalInfo(
        evaluator="medcalc", ground_truth="1.5", lower_limit="1.5", upper_limit="1.5", output_type="decimal"
    )
    agent = MedCalcEvalAgent(cfg)
    assert agent._match_answer("1.5")[0] is True
    assert agent._match_answer("1")[0] is False

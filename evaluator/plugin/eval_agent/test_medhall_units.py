"""The silent-unit-drift check treats a unit spelled in Chinese, plural or with µ as the same unit,
and still flags a real unit change."""

from __future__ import annotations

import pytest

from evaluator.plugin.eval_agent.medhall_normalizers import units_equal


@pytest.mark.parametrize("expected,extracted", [
    ("mg/day", "mg/日"), ("mg/day", "毫克/天"), ("days", "天"), ("weeks", "周"), ("hours", "小时"),
    ("μmol/L", "µmol/l"), ("mcg/min", "μg/min"), ("times/day", "次/日"), ("mg/hr", "mg/h"),
    ("mL/min/1.73m2", "ml/min/1.73m²"), ("beats/min", "beats per min"), ("×10^9/L", "x10^9/l"),
])
def test_same_unit(expected: str, extracted: str) -> None:
    assert units_equal(expected, extracted)


@pytest.mark.parametrize("expected,extracted", [("mg", "g"), ("mg/day", "mg"), ("mmol/L", "mg/dL"), ("days", "weeks")])
def test_different_unit(expected: str, extracted: str) -> None:
    assert not units_equal(expected, extracted)

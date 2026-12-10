"""MedHall llm_api: the system prompt mentions tools exactly when tools are bound.

llm_api binds the retrieve tools only when a case carries a tool_context. A prompt that promised
tools on the other cases made some models call tools that did not exist (Gemini returned
MALFORMED_FUNCTION_CALL, others wrote fake calls) and score 0 on an empty answer. The check runs
the real merge: metadata default, then the case's target_overrides.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import evaluator.plugin.eval_agent  # noqa: F401  (registers the plugins)
import evaluator.plugin.target_agent  # noqa: F401
from evaluator.core.bench_schema import find_target_spec, resolve_effective_target
from evaluator.utils.benchmark_reader import load_benchmark

_MEDHALL = Path(__file__).resolve().parents[3] / "benchmark" / "data" / "medhall"


@pytest.mark.parametrize("dataset", sorted(p.stem for p in _MEDHALL.glob("*.jsonl")))
def test_prompt_mentions_tools_iff_tools_bound(dataset: str) -> None:
    bench = load_benchmark("medhall", dataset)
    spec = find_target_spec(bench.target, "llm_api")
    for item in bench.items:
        target = resolve_effective_target(spec, {"model": "gpt-4.1"}, item.user.target_overrides.get("llm_api"))
        has_tools = bool(target.tool_context)
        mentions_tools = "tool" in (target.system_prompt or "").lower()
        assert has_tools == mentions_tools, f"{dataset}/{item.id}: tools bound={has_tools}, prompt mentions tools={mentions_tools}"

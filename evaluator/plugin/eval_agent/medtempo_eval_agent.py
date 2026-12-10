"""
MedtempoEvalAgent — scores one MedTEMPO-Bench item with the leaderboard's code

Registered name: "medtempo"

The five readings are the ones Health Memory Arena publishes per item, computed by the vendored
`evaluation.metrics` of medtempo-bench (tag eval-protocol-v2), all in 0–1 and higher is better:

    med_f1       medication F1 (ingredient + continue/stop/new); 0 when the run failed
    semr         1 − stale-evidence misuse rate
    overstop     1 − over-stopping rate
    stop_recall  share of truly stopped drugs called "stop"
    failure      1 if the run produced a valid answer, else 0

There is no total score. The case score is `med_f1` (the item-level reading every run has); the
five go into `eval_detail`, and `generator.medtempo.summarize` reports each one the way the
leaderboard does. A metric whose denominator is empty is None — "not applicable" is not a full
score — and the quality metrics are None on a failed run, which `failure` makes visible.

Without the bank's truth on disk the case is ungraded (`error`), not scored.
"""

from __future__ import annotations

from typing import Any, List, Literal

from langchain_core.messages.ai import UsageMetadata
from pydantic import BaseModel, ConfigDict, Field

from evaluator.core.interfaces.abstract_eval_agent import AbstractEvalAgent
from evaluator.core.schema import EvalResult, EvalTrace, SessionInfo, TestAgentMemory


class MedtempoEvalInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    evaluator: Literal["medtempo"] = Field(description="Evaluator type")
    bank: str = Field(default="synth_core200_v2n", description="Question bank")
    item: str = Field(description="<subject_id>_<hadm_id>")


def item_metrics(outcome: dict[str, Any], gold, resolve) -> dict[str, float | None]:
    """The five per-item readings from a target outcome (custom_content) and the item's truth."""
    from evaluator.vendor.medtempo.evaluation.metrics import (
        medication_reconciliation_score,
        over_stopping_rate,
        stale_evidence_misuse_rate,
    )
    from evaluator.vendor.medtempo.schema import Submission

    if outcome.get("failed"):
        return {"med_f1": 0.0, "semr": None, "overstop": None, "stop_recall": None, "failure": 0.0}
    sub = Submission.from_obj(outcome["submission"])
    untraceable = frozenset(gold.medication_untraceable)
    semr = stale_evidence_misuse_rate(sub, gold.validity).rate
    med = medication_reconciliation_score(sub, gold.medication_state, resolve, untraceable=untraceable)
    over = over_stopping_rate(sub, gold.medication_state, resolve, untraceable=untraceable).rate
    return {
        "med_f1": med.overall.f1,
        "semr": None if semr is None else 1.0 - semr,
        "overstop": None if over is None else 1.0 - over,
        "stop_recall": med.stop_recall,
        "failure": 1.0,
    }


class MedtempoEvalAgent(AbstractEvalAgent, name="medtempo", params_model=MedtempoEvalInfo):
    """MedTEMPO-Bench per-item scorer (code only, no LLM judge)"""

    _display_meta = {
        "icon": "M9 12.75L11.25 15 15 9.75M21 12a9 9 0 11-18 0 9 9 0 0118 0z",
        "color": "#0ea5e9",
        "features": ["Code-scored", "Medication reconciliation", "Stale-evidence misuse"],
    }
    _cost_meta = {"est_cost_per_case": 0.0}

    def __init__(self, eval_config: MedtempoEvalInfo, **kwargs: Any):
        super().__init__(eval_config, **kwargs)
        self.config: MedtempoEvalInfo = eval_config
        self.model = "code"

    @property
    def cost(self) -> UsageMetadata:
        return UsageMetadata(input_tokens=0, output_tokens=0, total_tokens=0)

    async def run(self, memory_list: List[TestAgentMemory], session_info: SessionInfo | None = None) -> EvalResult:
        from evaluator.utils.medtempo_bank import ingredient_resolver, load_gold

        outcome = next((m.target_response.custom_content for m in memory_list
                        if m.target_response and m.target_response.custom_content), None)
        if outcome is None:
            return EvalResult(result="error", score=0.0, feedback="medtempo: the target left no run record")
        gold = load_gold(self.config.bank, self.config.item)
        if gold is None:
            return EvalResult(result="error", score=0.0,
                              feedback=f"medtempo: no truth on disk for {self.config.bank}/{self.config.item}")
        metrics = item_metrics(outcome, gold, ingredient_resolver())
        shown = " · ".join(f"{k} {'—' if v is None else f'{v:.2f}'}" for k, v in metrics.items())
        feedback = f"[medtempo] {shown}" + (f" — run failed: {outcome.get('error', '')[:160]}"
                                            if outcome.get("failed") else "")
        return EvalResult(
            result="scored",
            score=metrics["med_f1"],
            feedback=feedback,
            trace=EvalTrace(eval_detail={"metrics": metrics, "recall_queries": outcome.get("recall_queries"),
                                         "model_calls": outcome.get("model_calls"), "error": outcome.get("error")}),
        )

"""评分的逐条明细：一行分数是由哪些引用、哪些用药条目的判定汇总出来的。

结果轨迹（`scripts/run_arms.py` 旁的 `*.trace.jsonl`）里的判分部分只从这里出，用的是与指标同一组
逐条判定函数（`metrics.citation_verdicts` / `metrics.medication_verdicts`），所以明细汇总回去必然等于
那一行的 SEMR 与用药 F1——明细与分数是同一份口径，不是另算一遍。
"""

from __future__ import annotations

from collections.abc import Collection, Mapping

from evaluator.vendor.medtempo.evaluation.metrics import (
    IngredientResolver,
    citation_verdicts,
    medication_verdicts,
)
from evaluator.vendor.medtempo.schema import GoldValidity, MedicationStatus, Submission


def scoring_detail(
    submission: Submission,
    validity_gold: Mapping[str, GoldValidity],
    medication_state: Mapping[str, MedicationStatus] | None,
    resolve: IngredientResolver | None,
    *,
    untraceable: Collection[str],
) -> dict:
    """→ {"citations": [...], "medications": [...] | None}（JSON 可直接落盘）。

    citations：state 的每条去重引用，带真值标签（valid / superseded / expired / unknowable，编造为 None）
    与 SEMR 去向（stale 进分子分母 / valid 只进分母 / unknowable、fabricated 出分母 / negated：条目判 stop
    或 resolved，出分母）。
    medications：提交的每条用药（含重复）与真值里漏列的每条，带判分（hit / status_mismatch /
    fabrication / omission / duplicate / untraceable：落在移出的新开药上、不计分）。该题没有用药真值时为 None
    （不适用，不是空）。
    """
    citations = [
        {"item_ref": v.item_ref, "unit_id": v.unit_id,
         "gold": None if v.gold is None else v.gold.value, "role": v.role.value}
        for v in citation_verdicts(submission, validity_gold)
    ]
    if medication_state is None:
        return {"citations": citations, "medications": None}
    if resolve is None:
        raise ValueError("有用药真值却没有成分解析器：用药判分无从落到成分键")
    medications = []
    for v in medication_verdicts(submission, medication_state, resolve, untraceable=untraceable):
        item = v.item
        medications.append({
            "key": v.key,
            "outcome": v.outcome.value,
            "index": None if item is None else item.index,
            "ingredient": None if item is None else item.ingredient,
            "rxcui": None if item is None else item.rxcui,
            "keyed_by": None if item is None else item.keyed_by,
            # 写了 rxcui 但与按名解析的成分不符：以名为准，这里记下来看编码错误率（§8.4）
            "rxcui_mismatch": None if item is None else item.rxcui_mismatch,
            "predicted": None if v.predicted is None else v.predicted.value,
            "gold": None if v.gold is None else v.gold.value,
        })
    return {"citations": citations, "medications": medications}

"""评测单元与真值的落盘格式（设计文档 §3 / §10.3）。

**题目与真值分两个目录、分两种文件**：`UNITS_DIR/<队列>/` 放每个评测单元的可见证据清单
（构造时物化，运行时只读），`GOLD_DIR/<队列>/` 放对应真值。运行侧（harness / baselines）
不许引用 `GOLD_DIR`，由依赖边界门把守。

格式是一单元一个 JSON：几百到一千多个单元，逐个可读、可 diff，比一个大文件好核查。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from evaluator.vendor.medtempo.corpus.mimic import CorpusError
from evaluator.vendor.medtempo.corpus.sources import EvidenceSource, canonical, source_of
from evaluator.vendor.medtempo.schema import (
    CarryoverItem,
    EvidenceUnit,
    GoldValidity,
    MedicationStatus,
    RefutingUnit,
    SlotType,
    SourceTier,
    TimeSource,
    UntraceableReason,
)


def unit_to_obj(unit: EvidenceUnit) -> dict[str, Any]:
    return {
        "unit_id": unit.unit_id,
        "admission_id": unit.admission_id,
        "text": unit.text,
        "event_time": unit.event_time.isoformat(),
        "record_time": unit.record_time.isoformat(),
        "time_source": unit.time_source.value,
        "source_tier": unit.source_tier.value,
        "concept": unit.concept,
    }


def unit_from_obj(obj: dict[str, Any]) -> EvidenceUnit:
    return EvidenceUnit(
        unit_id=obj["unit_id"],
        admission_id=obj["admission_id"],
        text=obj["text"],
        event_time=datetime.fromisoformat(obj["event_time"]),
        record_time=datetime.fromisoformat(obj["record_time"]),
        time_source=TimeSource(obj["time_source"]),
        source_tier=SourceTier(obj["source_tier"]),
        concept=obj["concept"],
    )


@dataclass(frozen=True)
class StoredUnit:
    """一个评测单元的题面：谁、第几次、截断时刻、可见证据（已按可见性物化），以及题库由哪些
    证据来源组成。

    `sources` 是题库**纳入了**哪些来源，不是这道题碰巧有哪些——纳入了但这道题一条也没有，
    与根本没纳入是两回事，只看可见证据分不出来。可见证据的来源必须都在其中。
    """

    subject_id: str
    hadm_id: str
    k: int
    t_k: datetime
    visible: tuple[EvidenceUnit, ...]
    sources: tuple[EvidenceSource, ...]

    def __post_init__(self) -> None:
        if not self.sources or canonical(self.sources) != self.sources:
            raise CorpusError(f"证据来源清单须非空且按规范顺序：{self.sources}")
        stray = {source_of(u.unit_id) for u in self.visible} - set(self.sources)
        if stray:
            raise CorpusError(f"可见证据含未声明的来源 {sorted(stray)}（声明 {self.sources}）")

    def to_obj(self) -> dict[str, Any]:
        return {
            "subject_id": self.subject_id,
            "hadm_id": self.hadm_id,
            "k": self.k,
            "t_k": self.t_k.isoformat(),
            "sources": [source.value for source in self.sources],
            "visible": [unit_to_obj(u) for u in self.visible],
        }

    @classmethod
    def from_obj(cls, obj: dict[str, Any]) -> StoredUnit:
        return cls(
            subject_id=obj["subject_id"],
            hadm_id=obj["hadm_id"],
            k=obj["k"],
            t_k=datetime.fromisoformat(obj["t_k"]),
            visible=tuple(unit_from_obj(u) for u in obj["visible"]),
            sources=tuple(EvidenceSource(s) for s in obj["sources"]),
        )


@dataclass(frozen=True)
class StoredGold:
    """一个评测单元的真值。`medication_state` 为 None = 用药 F1 在此单元不适用（规则 B）；
    `principal_diagnosis` 为 None = 第 k 次没有主诊断编码。

    `medication_untraceable`：从用药真值里移出的新开药（成分 rxcui → 原因），t_k 前上次出院之后的可见证据
    里没有它（`corpus.traceability`）。它们不在 `medication_state` 里，评分时落在这些成分上的提交整条剔除、
    不计分（`evaluation.metrics.medication_verdicts`）。**这个键是必有的**：没有它的真值文件是新开药
    可追溯规则（eval-protocol-v2）之前建的题库，按旧口径建、要用当时的提交评分，读到就报错。"""

    validity: dict[str, GoldValidity]
    medication_state: dict[str, MedicationStatus] | None
    carryover: tuple[CarryoverItem, ...]
    principal_diagnosis: str | None
    medication_untraceable: dict[str, UntraceableReason]

    def __post_init__(self) -> None:
        if self.medication_state is None:
            if self.medication_untraceable:
                raise CorpusError("用药真值不适用（None）却记了移出的新开药")
        elif set(self.medication_untraceable) & set(self.medication_state):
            raise CorpusError("移出的新开药仍在用药真值里："
                              f"{sorted(set(self.medication_untraceable) & set(self.medication_state))}")

    def to_obj(self) -> dict[str, Any]:
        return {
            "validity": {uid: label.value for uid, label in self.validity.items()},
            "medication_state": (
                None if self.medication_state is None
                else {rxcui: s.value for rxcui, s in self.medication_state.items()}
            ),
            UNTRACEABLE_KEY: {
                rxcui: reason.value for rxcui, reason in self.medication_untraceable.items()
            },
            "carryover": [
                {
                    "slot_type": item.slot_type.value,
                    "key": item.key,
                    "label": item.label,
                    "confirmed_at_k": item.confirmed_at_k,
                    "refuting_candidates": [
                        {"unit_id": r.unit_id, "source_tier": r.source_tier.value}
                        for r in item.refuting_candidates
                    ],
                }
                for item in self.carryover
            ],
            "principal_diagnosis": self.principal_diagnosis,
        }

    @classmethod
    def from_obj(cls, obj: dict[str, Any]) -> StoredGold:
        if UNTRACEABLE_KEY not in obj:
            raise CorpusError(
                f"真值文件没有 {UNTRACEABLE_KEY}：这是新开药可追溯规则（eval-protocol-v2）之前建的题库。"
                "按旧口径评分请检出当时的提交；按新口径用 `synth_bank.py retrace` 另存新库名重建真值")
        state = obj["medication_state"]
        return cls(
            validity={uid: GoldValidity(v) for uid, v in obj["validity"].items()},
            medication_state=(
                None if state is None else {r: MedicationStatus(s) for r, s in state.items()}
            ),
            carryover=tuple(
                CarryoverItem(
                    slot_type=SlotType(item["slot_type"]),
                    key=item["key"],
                    label=item["label"],
                    confirmed_at_k=item["confirmed_at_k"],
                    refuting_candidates=tuple(
                        RefutingUnit(unit_id=r["unit_id"], source_tier=SourceTier(r["source_tier"]))
                        for r in item["refuting_candidates"]
                    ),
                )
                for item in obj["carryover"]
            ),
            principal_diagnosis=obj["principal_diagnosis"],
            medication_untraceable={
                rxcui: UntraceableReason(reason) for rxcui, reason in obj[UNTRACEABLE_KEY].items()
            },
        )


#: 真值文件里记移出的新开药的键（它的有无区分新旧口径的题库，见 `StoredGold`）
UNTRACEABLE_KEY = "medication_untraceable"


def unit_file(directory: Path, subject_id: str, hadm_id: str) -> Path:
    return directory / f"{subject_id}_{hadm_id}.json"


def write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))

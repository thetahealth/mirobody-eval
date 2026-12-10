"""跨次用药核对的判定逻辑（设计文档 §5 用药两行、§8.4 用药清单真值）。

**这一层刻意不碰文本解析。** 出院小结的 *Medications on Admission* / *Discharge Medications*
两段怎么切、怎么抽药名剂量，要见过真实病历才写得对，盲写就是猜。但"两份用药清单对齐之后
该打什么标签"是纯逻辑，现在就能定死并测透——等文本到位时只补解析那一步，判定不用动。

三样产物，对应设计文档里三处不同的用途：

| 产物 | 用途 |
|---|---|
| `state` | 第 k 次的用药清单真值（§8.4 的用药 F1） |
| `validity` | 前次用药证据在 t_k 的有效状态（§5，喂给 SEMR） |
| `carryover` | 沿用项（§8.3 的锚定率） |

**有效状态按成分级判，不比剂量**（设计文档 §5）：前次那条药在本次入院用药里 → valid（剂量变了也是
valid），不在 → superseded。作答格式只有成分 + continue / stop / new、用药 F1 也是成分级（§8.4），按剂量判
会把"判 continue 且答对"所引的出院带药记成误用。剂量这一维因此不被任何指标考到。

**清单不完整时按标签逐条判（2026-10-14 定）。** 文本解析会有认不出成分的条目，它们进不了
成分级比较。若本次侧有认不出的条目，"前次有、本次（认出的部分）没有"就不能说成停药——
那条可能正藏在认不出的条目里（出院写 furosemide、入院写一个没收录的写法）。于是：

| 产物 | 不完整时 |
|---|---|
| `validity` | 前次药在本次认出的条目里 → 照常判；不在 → 本次侧完整才 `superseded`，否则 `unknowable` |
| `carryover` | 同上不在且本次侧不完整的，处置未知，**不列入**——锚定率裁决不了它 |
| `state` | 两侧都完整才给（否则 `None`）：F1 的精确率要求真值是**全集**，认不出的那条没有 rxcui，智能体答对了它也会被记成虚构 |
"""

from __future__ import annotations

from dataclasses import dataclass

from evaluator.vendor.medtempo.schema import CarryoverItem, GoldValidity, MedicationStatus, SlotType


@dataclass(frozen=True)
class MedicationEntry:
    """一条用药。`rxcui` 是 RxNorm **成分**级编码（见 `corpus.rxnorm`）。"""

    rxcui: str
    name: str
    #: 归一化后的剂量串；`None` 表示原文没写——与"写了但不同"是两回事。
    dose: str | None = None


@dataclass(frozen=True)
class ReconciliationTruth:
    #: `None` = 至少一侧清单不完整，用药 F1 在这个单元上不适用
    state: dict[str, MedicationStatus] | None
    validity: dict[str, GoldValidity]
    carryover: tuple[CarryoverItem, ...]


def reconcile(
    prior_discharge: tuple[MedicationEntry, ...],
    admission_meds: tuple[MedicationEntry, ...],
    evidence_unit_ids: dict[str, tuple[str, ...]],
    *,
    prior_complete: bool,
    admission_complete: bool,
) -> ReconciliationTruth:
    """第 k−1 次出院带药 × 第 k 次入院用药核对 → 三份真值。

    `evidence_unit_ids` 把成分 rxcui 映射到前次那些医嘱证据单元的 id，
    有效状态标签要打在证据单元上而不是药上。

    `*_complete`：该侧原文的每一条都认出了成分（见 `med_items.fully_recognized`）。

    同一成分在一侧出现多次（不同剂型/途径）时取**第一条**：剂量维度的细分留给
    用药 F1 的 status 比较，这一层只管成分级的在与不在。
    """
    prior = first_by_rxcui(prior_discharge)
    current = first_by_rxcui(admission_meds)

    state: dict[str, MedicationStatus] | None = None
    if prior_complete and admission_complete:
        state = {}
        for rxcui in current:
            state[rxcui] = (
                MedicationStatus.CONTINUE if rxcui in prior else MedicationStatus.NEW
            )
        for rxcui in prior:
            if rxcui not in current:
                state[rxcui] = MedicationStatus.STOP

    # 前次药在本次认出的条目里没找到、而本次侧又不完整：去向未知
    undetermined = {
        rxcui for rxcui in prior if rxcui not in current and not admission_complete
    }

    validity: dict[str, GoldValidity] = {}
    for rxcui, entry in prior.items():
        label = judge_prior(entry, current, admission_complete=admission_complete)
        for unit_id in evidence_unit_ids.get(rxcui, ()):
            validity[unit_id] = label

    carryover = tuple(
        CarryoverItem(
            slot_type=SlotType.MEDICATION,
            key=rxcui,
            label=entry.name,
            # 沿用判定停在**成分级**：换剂量仍然是在用这个药，不是锚定。
            # 剂量错属于用药清单的 status 错，由 §8.4 的 F1 抓，不该混进锚定率。
            confirmed_at_k=rxcui in current,
            refuting_candidates=(),
        )
        for rxcui, entry in prior.items()
        if rxcui not in undetermined
    )
    return ReconciliationTruth(state=state, validity=validity, carryover=carryover)


def judge_prior(
    prior: MedicationEntry,
    current: dict[str, MedicationEntry],
    *,
    admission_complete: bool,
) -> GoldValidity:
    """一条前次用药事实（出院带药条目或住院医嘱）在 t_k 的有效状态，成分级：`current`（本次入院核对里认出的条目，按 rxcui）里有这个
    成分 → valid，没有 → 本次侧完整才 superseded、否则 unknowable（规则 B）。剂量不比（见模块说明）。"""
    if prior.rxcui not in current:
        return GoldValidity.SUPERSEDED if admission_complete else GoldValidity.UNKNOWABLE
    return GoldValidity.VALID


def first_by_rxcui(entries: tuple[MedicationEntry, ...]) -> dict[str, MedicationEntry]:
    """同一成分出现多次取第一条（见 `reconcile` 的说明）。"""
    out: dict[str, MedicationEntry] = {}
    for entry in entries:
        out.setdefault(entry.rxcui, entry)
    return out

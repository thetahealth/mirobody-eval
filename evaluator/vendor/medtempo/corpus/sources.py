"""证据来源：一个题库的证据由哪几类表组合而成（设计文档 §3.1）。

来源由调用方**显式列出**，并写进每个题面文件。不做"表在就读、不在就跳过"：那样一个题库缺了
哪类证据只能事后去猜，而缺医嘱的题库与缺检验的题库考的不是一回事——智能体能看到什么、
哪些有效状态标签可判定，都随来源变。
"""

from __future__ import annotations

from collections.abc import Iterable
from enum import StrEnum
from string import ascii_lowercase

from evaluator.vendor.medtempo.corpus.mimic import CorpusError


class EvidenceSource(StrEnum):
    """定义顺序即规范顺序：元数据里的来源清单按它排，与命令行写法无关。"""

    NOTES = "notes"
    DIAGNOSES = "dx"
    ORDERS = "orders"
    LABS = "labs"
    #: 院外门诊记录（MIMIC hosp/omr 型：血压、体重、BMI、eGFR……，日期级）。目前只有合成版产出
    #: （`synth/assemble.py`）；MIMIC 版尚未接入（omr 表还在下载），`build_units` 收到它直接报错。
    OMR = "omr"


#: 每类结构化来源要读的 hosp 表。出院小结不在 hosp 下（mimic-iv-note），由 `note_units` 构建。
#: omr 不在这里：MIMIC 版还没有它的单元构造（见 `EvidenceSource.OMR`）。
SOURCE_TABLES: dict[EvidenceSource, tuple[str, ...]] = {
    EvidenceSource.DIAGNOSES: ("diagnoses_icd", "d_icd_diagnoses"),
    EvidenceSource.ORDERS: ("prescriptions", "pharmacy"),
    EvidenceSource.LABS: ("labevents", "d_labitems"),
}
#: 全部结构化来源。只给表齐全的数据集用（demo 子集）——完整库按到货情况逐个列。
STRUCTURED_SOURCES: tuple[EvidenceSource, ...] = tuple(
    s for s in EvidenceSource if s in SOURCE_TABLES
)

#: unit_id 的类型标记：`U{subject_id}_{标记}{源行标识}`。构造侧与 `source_of` 共用这一份。
UNIT_ID_TAGS: dict[EvidenceSource, str] = {
    EvidenceSource.NOTES: "ds",
    EvidenceSource.DIAGNOSES: "dx",
    EvidenceSource.ORDERS: "rx",
    EvidenceSource.LABS: "lab",
    EvidenceSource.OMR: "omr",
}
_SOURCE_BY_TAG = {tag: source for source, tag in UNIT_ID_TAGS.items()}


def canonical(sources: Iterable[EvidenceSource]) -> tuple[EvidenceSource, ...]:
    """去重并按规范顺序排列；重复列出同一来源报错——那多半是写错了另一个。"""
    listed = list(sources)
    if len(set(listed)) != len(listed):
        raise CorpusError(f"证据来源重复：{[s.value for s in listed]}")
    return tuple(s for s in EvidenceSource if s in listed)


def parse_sources(raw: str) -> tuple[EvidenceSource, ...]:
    """命令行写法 `notes,dx,orders` → 规范顺序的来源元组。空、认不出、重复一律报错。"""
    names = [name.strip() for name in raw.split(",")]
    if not raw.strip() or any(not name for name in names):
        raise CorpusError(f"证据来源清单为空或含空项：{raw!r}")
    known = {source.value: source for source in EvidenceSource}
    unknown = [name for name in names if name not in known]
    if unknown:
        raise CorpusError(f"认不出的证据来源 {unknown}，可选 {sorted(known)}")
    return canonical(known[name] for name in names)


def source_of(unit_id: str) -> EvidenceSource:
    """按 unit_id 的类型标记认出单元来自哪类来源。"""
    head, _, rest = unit_id.partition("_")
    tag = rest[: len(rest) - len(rest.lstrip(ascii_lowercase))]
    if not head.startswith("U") or tag not in _SOURCE_BY_TAG:
        raise CorpusError(f"认不出来源的 unit_id {unit_id!r}")
    return _SOURCE_BY_TAG[tag]

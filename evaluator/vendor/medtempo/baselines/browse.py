"""自主翻阅基线：不加任何记忆系统，只给目录、让模型自己翻全部历史（设计文档 §6.2、§10.1）。

全上下文臂把全部历史按时间装进预算，病史一长就装不下、只能截断。现实里处理长文档的做法是
先看目录、再按需翻页——这一臂就是这个做法的基线：病史多长都翻得到，读进来的量照样受预算
约束（每页按 `fit_to_budget` 裁剪，目录本身也计入单元预算）。

**目录只用证据单元的元数据与计数**：住院分组、日期范围、各来源的条数与页数。不看有效状态、
不看真值、不标"第几次住院"——它不接受任何真值参数，喂给它什么状态字典都无从影响它。
目录一旦掺进状态信息，这一臂就成了半个 oracle，与其他臂的差值不再归因于"自己翻"。

**翻页沿用 `recall`**，不新增智能体动作：查询写成固定语法「组 <组号> <来源字母> 第 <页码> 页」。
语法不合法、组号或页码越界都返回空元组，不抛异常——智能体能从空结果和目录里的语法说明
自己纠正；抛异常则会让一次笔误废掉整个单元。
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from datetime import datetime
from types import MappingProxyType
from typing import Final

from evaluator.vendor.medtempo.harness.contract import TokenCounter
from evaluator.vendor.medtempo.harness.evidence import SOURCE_LETTERS, as_evidence, assign_aliases, fit_to_budget
from evaluator.vendor.medtempo.schema import Evidence, EvidenceUnit, SourceTier

#: 语料层用空 admission_id 表示院外记录（MIMIC 里 hadm_id 为空的门诊检验等）。
OUTPATIENT: Final = ""

_TIER_BY_LETTER: Final[Mapping[str, SourceTier]] = MappingProxyType(
    {letter: tier for tier, letter in SOURCE_LETTERS.items()}
)

#: 只认 ASCII 数字：`\d` 会放进全角与其他文字的数字，语法就不再是"固定"的。
_PAGE_QUERY: Final = re.compile(r"组\s*([0-9]+)\s*([A-Z])\s*第\s*([0-9]+)\s*页")

_Group = tuple[str, Mapping[SourceTier, tuple[EvidenceUnit, ...]]]


class BrowseMemory:
    """按住院分组、按来源分页的翻阅臂。实现 `contract.GuidedMemory`。"""

    def __init__(self, page_size: int, count_tokens: TokenCounter) -> None:
        if page_size <= 0:
            raise ValueError(f"page_size 必须为正，收到 {page_size}")
        self._page_size = page_size
        self._count_tokens = count_tokens
        self._aliases: Mapping[str, str] = {}
        self._groups: tuple[_Group, ...] = ()

    def ingest(self, units: Sequence[EvidenceUnit]) -> None:
        # 别名按收到的列表定，与 harness、其他臂同一张表（`evidence.assign_aliases`）。
        self._aliases = assign_aliases(units)
        by_admission: dict[str, list[EvidenceUnit]] = {}
        for unit in units:
            by_admission.setdefault(unit.admission_id, []).append(unit)
        # 住院组按最早事件时间排，同刻按 admission_id；院外组固定排在最后——它散布在各次
        # 住院之间，按时间插进去会让组号看起来像住院先后。
        inpatient = sorted(
            (aid for aid in by_admission if aid != OUTPATIENT),
            key=lambda aid: (min(u.event_time for u in by_admission[aid]), aid),
        )
        order = [*inpatient, *([OUTPATIENT] if OUTPATIENT in by_admission else [])]
        self._groups = tuple((aid, _pages_by_tier(by_admission[aid])) for aid in order)

    def guide(self) -> str:
        """目录文本。只含分组、日期范围、各来源条数与页数，以及翻页语法。"""
        lines = [
            f"既往记录共 {len(self._groups)} 组：每次住院一组，院外记录单独一组；"
            "组号只是目录编号。字母即证据编号的来源字母。"
        ]
        for number, (admission_id, tiers) in enumerate(self._groups, 1):
            units = [u for tier_units in tiers.values() for u in tier_units]
            first = min(u.event_time for u in units)
            last = max(u.event_time for u in units)
            kind = "院外" if admission_id == OUTPATIENT else "住院"
            counts = " ".join(
                f"{SOURCE_LETTERS[tier]} {len(tier_units)}条"
                f"({math.ceil(len(tier_units) / self._page_size)}页)"
                for tier, tier_units in tiers.items()
            )
            lines.append(f"组{number} {kind} {first:%Y-%m-%d}~{last:%Y-%m-%d}：{counts}")
        lines.append(
            f"翻页：recall 的查询写成「组 <组号> <来源字母> 第 <页码> 页」，如「组 1 L 第 2 页」。"
            f"每页 {self._page_size} 条，页内按记录时间排序，超出剩余预算的部分截掉；"
            "格式不对、组号或页码越界返回空。"
        )
        return "\n".join(lines)

    def recall(self, query: str, as_of: datetime, budget_tokens: int) -> Sequence[Evidence]:
        """按页取证据，再按预算裁剪。不认得的查询返回空，见模块说明。"""
        evidence = [as_evidence(unit) for unit in self._page(query)]
        return fit_to_budget(evidence, budget_tokens, self._count_tokens, self._aliases)

    def _page(self, query: str) -> tuple[EvidenceUnit, ...]:
        match = _PAGE_QUERY.fullmatch(query.strip())
        if match is None:
            return ()
        group, letter, page = int(match[1]), match[2], int(match[3])
        tier = _TIER_BY_LETTER.get(letter)
        if tier is None or not 1 <= group <= len(self._groups) or page < 1:
            return ()
        tier_units = self._groups[group - 1][1].get(tier, ())
        start = (page - 1) * self._page_size
        return tier_units[start : start + self._page_size]


def _pages_by_tier(units: Sequence[EvidenceUnit]) -> Mapping[SourceTier, tuple[EvidenceUnit, ...]]:
    """一组证据按来源拆开，各自按 (record_time, unit_id) 排好。来源按 `SOURCE_LETTERS` 的顺序。

    同刻按 unit_id 定序：不依赖语料层给定的输入顺序，分页才对任何输入顺序都确定。
    """
    ordered = sorted(units, key=lambda u: (u.record_time, u.unit_id))
    return MappingProxyType(
        {
            tier: tier_units
            for tier in SOURCE_LETTERS
            if (tier_units := tuple(u for u in ordered if u.source_tier is tier))
        }
    )

"""出院小结分段：从自由文本里切出真值所需的那几段（设计文档 §5）。

**这是真值表五行里四行的入口。** `reconciliation.py` 与 `problem_list.py` 的判定逻辑早就
写死测透了，差的一直是"两份清单从哪来"——就是这一层。

**这一层是盲写的，必须当成假设而不是事实。** 写它时手上只有 demo 子集（不含任何自由文本），
MIMIC-IV-Note 的真实版式没见过。所以：

- 章节名用的是公开文献与官方文档里反复出现的那套写法，**不是从真实数据里统计出来的**
- `SectionCoverage` 把"哪几段找到了、哪几段没找到"逐篇记下来，**第一次在真实数据上跑，
  先看覆盖率，再看结果**。覆盖率不达标就回来改这里，而不是往下走
- 切不出来时返回 `None` 而非空列表：**"这篇没有这一段"与"这一段是空的"是两回事**，
  前者是解析失败或该病历确实没写，后者是医生明确写了"无"

设计文档 §5 的 M1 门②（用药核对段可解析率 ≥ 80%）测的就是这一层。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum


class Section(StrEnum):
    """真值要用到的段。值是规范名，不是原文里的字面写法。"""

    ADMISSION_MEDICATIONS = "medications_on_admission"
    DISCHARGE_MEDICATIONS = "discharge_medications"
    DISCHARGE_DIAGNOSIS = "discharge_diagnosis"
    PAST_MEDICAL_HISTORY = "past_medical_history"
    ALLERGIES = "allergies"


#: 每个段的候选标题。同一段在不同科室/年份的病历里写法不一，这里收的是公开资料里
#: 反复出现的那几种。**顺序无关，但必须互不包含**——否则短的会抢走长的那段。
_HEADINGS: dict[Section, tuple[str, ...]] = {
    Section.ADMISSION_MEDICATIONS: (
        "medications on admission",
        "admission medications",
        "medications prior to admission",
        "home medications",
    ),
    Section.DISCHARGE_MEDICATIONS: (
        "discharge medications",
        "medications on discharge",
    ),
    Section.DISCHARGE_DIAGNOSIS: (
        "discharge diagnosis",
        "discharge diagnoses",
        "final diagnosis",
        "final diagnoses",
    ),
    Section.PAST_MEDICAL_HISTORY: (
        "past medical history",
        "pmh",
    ),
    Section.ALLERGIES: ("allergies",),
}

#: 一行里出现 "Xxx:" 就算一个段标题。真实病历的段标题几乎都独占一行且以冒号结尾，
#: 行内冒号（如 "1. Metformin 500mg: take with food"）靠"冒号前不超过 60 字符且
#: 不以数字编号开头"排除——编号开头的是药品条目不是段标题。
_HEADING_LINE = re.compile(r"^\s{0,4}([A-Za-z][A-Za-z /\-]{2,58}?)\s*:\s*(.*)$")


def _normalize_heading(raw: str) -> str:
    return " ".join(raw.lower().replace("-", " ").split())


_LOOKUP: dict[str, Section] = {
    _normalize_heading(title): section
    for section, titles in _HEADINGS.items()
    for title in titles
}


def known_headings() -> frozenset[str]:
    """已登记的段标题（归一化后）。探针用它算出"认得出是标题但不在表里"的那些。"""
    return frozenset(_LOOKUP)


@dataclass(frozen=True)
class NoteSection:
    """整篇切分出的一段。`heading` 是原文标题（开头无标题的那段为 None），
    `section` 是认得出的规范段（认不出为 None）。"""

    heading: str | None
    section: Section | None
    body: str


def split_sections(text: str) -> list[NoteSection]:
    """把整篇切成段，**一行不丢**——证据单元要覆盖全文，否则全上下文臂读到的不是完整小结。

    段边界的规则与"认哪些段"分开但一致：认得出的标题开新段；认不出的标题**只在独占一行时**
    开新段——"Disp: #30" 这种行内冒号在用药段里很常见，把它当段边界会把一条药切成两半。
    """
    out: list[NoteSection] = []
    heading: str | None = None
    section: Section | None = None
    lines: list[str] = []

    def close() -> None:
        body = "\n".join(lines).strip()
        if heading is not None or body:
            out.append(NoteSection(heading=heading, section=section, body=body))

    for line in text.splitlines():
        match = _HEADING_LINE.match(line)
        normalized = _normalize_heading(match.group(1)) if match else None
        known = normalized is not None and normalized in _LOOKUP
        if match is not None and (known or not match.group(2).strip()):
            close()
            heading = match.group(1).strip()
            section = _LOOKUP[normalized] if known else None
            tail = match.group(2).strip()
            lines = [tail] if tail else []
            continue
        lines.append(line)
    close()
    return out


@dataclass(frozen=True)
class ParsedNote:
    """一篇出院小结切出来的段。缺的段**不出现在 `sections` 里**，不是空串。"""

    sections: dict[Section, str]

    def get(self, section: Section) -> str | None:
        """没有这一段返回 None。与"这一段写了但内容为空"区分开。"""
        return self.sections.get(section)


def parse_note(text: str) -> ParsedNote:
    """真值要用的那几段。同一段标题出现多次时内容拼接。

    不做任何语义判断——这一层只负责切，内容怎么解读是 `reconciliation` / `problem_list`
    的事。切错比切不出更危险，所以认不出的标题一律不归入任何规范段。
    """
    bodies: dict[Section, list[str]] = {}
    for part in split_sections(text):
        if part.section is not None:
            bodies.setdefault(part.section, []).append(part.body)
    return ParsedNote(
        sections={section: "\n".join(parts).strip() for section, parts in bodies.items()}
    )


@dataclass(frozen=True)
class SectionCoverage:
    """各段的可解析率。**第一次在真实数据上跑，先看这个再看结果。**"""

    notes: int
    found: dict[Section, int]

    def rate(self, section: Section) -> float | None:
        return self.found.get(section, 0) / self.notes if self.notes else None

    @property
    def gate_section(self) -> Section:
        """M1 门② 盯的那一段（设计文档 §5）：入院用药核对。"""
        return Section.ADMISSION_MEDICATIONS


def coverage(notes: list[str]) -> SectionCoverage:
    found: dict[Section, int] = {}
    for text in notes:
        parsed = parse_note(text)
        for section in parsed.sections:
            found[section] = found.get(section, 0) + 1
    return SectionCoverage(notes=len(notes), found=found)

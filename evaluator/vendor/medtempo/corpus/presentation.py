"""第 k 次入院交给智能体的本次信息（设计文档 §2.1）：抽取、泄露检查、落盘格式。

设计文档写的输入是"第 k 次住院的主诉与现病史"。两者都只能从第 k 次的记录里来，而第 k 次的记录
属于真值侧，所以这里**逐项决定给什么**，不整段搬：

- **主诉给**。它是入院那一刻接诊医生就有的信息，不依赖住院中发生的事。但主诉也可能写成
  "因停用某药入院""华法林过量"——那等于把用药核对的答案交出去。所以先扫一遍：词表里的药名
  （`IngredientLexicon`，与用药真值同一份）与"说的是用药这件事"的写法
  （`configs/run.toml [presentation]`）换成 "___" 并计数，不整条删——"___ toxicity"
  仍是"因药物入院"，但不再说是哪种药、停没停，而删掉整条会把能给的症状也一并拿走。
- **现病史不给（合成版）**。合成版第 k 次小结的 HPI 是写作模型照事实层写的，事实里有"上次出院以来的
  门诊用药变化"与原因（`synth.writer.build_messages`），HPI 会逐条复述——给了它，用药核对就成了
  阅读理解。真实病历的 HPI 同样常写"自上次出院后停用某药"，要给就得先有可靠的逐句抹除，那是另一件事。
- **年龄、性别给**。入院登记就有，与答案无关。

这一层只管"给什么、怎么抹、怎么存"；从哪份记录里抽由题源决定（合成版见 `scripts/synth_bank.py
presentation`，MIMIC 版待 `build_full.py` 从第 k 次小结的 Chief Complaint 段抽）。
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evaluator.vendor.medtempo.corpus.med_items import MAX_NAME_WORDS, IngredientLexicon
from evaluator.vendor.medtempo.corpus.mimic import CorpusError
from evaluator.vendor.medtempo.corpus.notes import split_sections
from evaluator.vendor.medtempo.corpus.store import read_json, unit_file
from evaluator.vendor.medtempo.schema import Presentation

#: 抹掉的写法换成这个。MIMIC 去标识用的就是它，模型见过，不会当成内容
SCRUB_MARK = "___"

_TOKEN = re.compile(r"[A-Za-z0-9]+")

_CHIEF_COMPLAINT = "chief complaint"


def chief_complaint_section(note_text: str) -> str | None:
    """小结里 Chief Complaint 段的正文。没有这一段返回 None；出现不止一次报错——两段主诉
    不知道该信哪段，猜一个就是静默选择。"""
    bodies = [part.body for part in split_sections(note_text)
              if part.heading is not None
              and " ".join(part.heading.lower().split()) == _CHIEF_COMPLAINT]
    if len(bodies) > 1:
        raise CorpusError(f"小结里有 {len(bodies)} 段 Chief Complaint")
    return bodies[0] if bodies else None


def scrub_chief_complaint(
    text: str, lexicon: IngredientLexicon, change_terms: Sequence[tuple[str, ...]],
) -> tuple[str, tuple[str, ...]]:
    """抹掉主诉里会泄露用药答案的写法 →（抹过的主诉, 被抹掉的原文片段）。

    从左到右，每处取最长的整词命中（药名与用药写法谁长取谁），命中后跳过它覆盖的词。
    药名查词表的全部名字（成分、商品名、同义词）——主诉里的商品名多半首字母大写，但
    小写的 "coumadin" 一样是泄露，这里不像正文质检那样要求大写。
    """
    tokens = list(_TOKEN.finditer(text))
    words = [t.group().lower() for t in tokens]
    terms = set(change_terms)
    longest_term = max((len(t) for t in terms), default=0)
    spans: list[tuple[int, int]] = []
    start = 0
    while start < len(words):
        for length in range(min(len(words) - start, max(MAX_NAME_WORDS, longest_term)), 0, -1):
            key = tuple(words[start:start + length])
            if key in terms or lexicon.lookup(key) is not None:
                spans.append((tokens[start].start(), tokens[start + length - 1].end()))
                start += length
                break
        else:
            start += 1
    scrubbed = tuple(text[a:b] for a, b in spans)
    for a, b in reversed(spans):
        text = f"{text[:a]}{SCRUB_MARK}{text[b:]}"
    return text, scrubbed


@dataclass(frozen=True)
class StoredPresentation:
    """一个评测单元的呈现信息落盘格式。`scrubbed` 记被抹掉的原文片段，供核查与计数。"""

    subject_id: str
    hadm_id: str
    presentation: Presentation
    scrubbed: tuple[str, ...]

    def to_obj(self) -> dict[str, Any]:
        p = self.presentation
        return {
            "subject_id": self.subject_id,
            "hadm_id": self.hadm_id,
            "chief_complaint": p.chief_complaint,
            "age": p.age,
            "sex": p.sex,
            "hpi": p.hpi,
            "scrubbed": list(self.scrubbed),
        }

    @classmethod
    def from_obj(cls, obj: dict[str, Any]) -> StoredPresentation:
        keys = {"subject_id", "hadm_id", "chief_complaint", "age", "sex", "hpi", "scrubbed"}
        if set(obj) != keys:
            raise CorpusError(f"呈现信息的键不对：多出 {sorted(set(obj) - keys)}，"
                              f"缺少 {sorted(keys - set(obj))}")
        if obj["sex"] not in (None, "F", "M"):
            raise CorpusError(f"性别只能是 F / M / null，收到 {obj['sex']!r}")
        return cls(
            subject_id=obj["subject_id"],
            hadm_id=obj["hadm_id"],
            presentation=Presentation(chief_complaint=obj["chief_complaint"], age=obj["age"],
                                      sex=obj["sex"], hpi=obj["hpi"]),
            scrubbed=tuple(obj["scrubbed"]),
        )


def read_presentations(
    directory: Path, keys: Iterable[tuple[str, str]],
) -> dict[tuple[str, str], Presentation]:
    """读一个题库的呈现信息。**缺文件的单元不进返回值**——缺了算不算错由调用方定（合成版必须齐，
    MIMIC 版在 `build_full.py` 抽主诉之前没有）。文件里的单元键与文件名对不上报错。"""
    out: dict[tuple[str, str], Presentation] = {}
    for subject_id, hadm_id in keys:
        path = unit_file(directory, subject_id, hadm_id)
        if not path.is_file():
            continue
        stored = StoredPresentation.from_obj(read_json(path))
        if (stored.subject_id, stored.hadm_id) != (subject_id, hadm_id):
            raise CorpusError(f"{path.name} 里写的是 {stored.subject_id}_{stored.hadm_id}")
        out[(subject_id, hadm_id)] = stored.presentation
    return out

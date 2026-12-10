"""MIMIC-IV 表的读取与评测单元抽取。

demo 子集（100 患者、开放许可、无需授权）与完整库的 schema 完全相同，所以这一层对两者
通用：`root` 指哪套就读哪套。这不是为兼容性做的抽象，是 MIMIC 本身的事实——也正因如此，
M1 的可行性门可以先在 demo 上跑，不必等 PhysioNet 授权。
"""

from __future__ import annotations

import csv
import gzip
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

TIME_FORMAT = "%Y-%m-%d %H:%M:%S"


class CorpusError(ValueError):
    """源数据不符合预期。"""


def parse_time(raw: str) -> datetime | None:
    """空串 = 该时间戳缺失，返回 None；格式不对则报错。

    缺失与"解析不了"必须分开：前者是 MIMIC 的正常情况（如未出院的 dischtime），
    后者是我们读错了表，静默跳过就会让后面的统计悄悄失真。
    """
    if not raw:
        return None
    try:
        return datetime.strptime(raw, TIME_FORMAT)
    except ValueError as exc:
        raise CorpusError(f"认不出的时间戳 {raw!r}") from exc


@dataclass(frozen=True)
class MimicSource:
    """指向一套 MIMIC-IV 数据（完整库或 demo）。`root` 是含 `hosp/` 的目录。"""

    root: Path

    def _path(self, table: str) -> Path:
        return self.root / "hosp" / f"{table}.csv.gz"

    def require(self, tables: Iterable[str]) -> None:
        """一次性查齐要用的表。`read` 是惰性的，缺表要等读到那一步才报——在大表之后
        才发现缺一张小表，前面几十分钟就白跑了。"""
        missing = [table for table in tables if not self._path(table).is_file()]
        if missing:
            raise CorpusError(f"{self.root / 'hosp'} 缺少 MIMIC 表：{', '.join(missing)}")

    def read(self, table: str) -> Iterator[dict[str, str]]:
        path = self._path(table)
        if not path.is_file():
            raise CorpusError(f"缺少 MIMIC 表 {table}：{path}")
        with gzip.open(path, "rt", newline="") as fh:
            yield from csv.DictReader(fh)


@dataclass(frozen=True)
class Admission:
    subject_id: str
    hadm_id: str
    admittime: datetime
    dischtime: datetime | None
    deathtime: datetime | None

    @property
    def died(self) -> bool:
        return self.deathtime is not None


@dataclass(frozen=True)
class EvalUnit:
    """一个评测单元：患者的第 k 次住院（k 从 1 计；评测只取 k ≥ 2）。

    `t_k` = 本次入院时刻，即可见性截断点。`prior_hadm_ids` 是构建记忆的原料来源。
    """

    subject_id: str
    hadm_id: str
    k: int
    t_k: datetime
    prior_hadm_ids: tuple[str, ...]


def load_admissions(source: MimicSource) -> dict[str, list[Admission]]:
    """按患者分组、按入院时刻排序的住院列表。"""
    by_patient: dict[str, list[Admission]] = defaultdict(list)
    for row in source.read("admissions"):
        admittime = parse_time(row["admittime"])
        if admittime is None:
            raise CorpusError(f"住院 {row['hadm_id']} 没有入院时刻")
        by_patient[row["subject_id"]].append(
            Admission(
                subject_id=row["subject_id"],
                hadm_id=row["hadm_id"],
                admittime=admittime,
                dischtime=parse_time(row["dischtime"]),
                deathtime=parse_time(row["deathtime"]),
            )
        )
    for admissions in by_patient.values():
        admissions.sort(key=lambda a: (a.admittime, a.hadm_id))
    return dict(by_patient)


def eval_units(
    by_patient: dict[str, list[Admission]],
    min_admissions: int,
    drop_terminal: bool = True,
) -> list[EvalUnit]:
    """抽取评测单元。

    `drop_terminal` 丢掉死亡出院的那一次住院——它没有"下一次"，也不该作为被预测的
    目标（设计文档 §7.2 的终末期过滤）。丢的是单元，不是患者：该患者之前的住院
    仍然可以作为记忆原料。
    """
    if min_admissions < 2:
        raise CorpusError("评测单元要求 k ≥ 2，min_admissions 不能小于 2")

    units: list[EvalUnit] = []
    for subject_id, admissions in sorted(by_patient.items()):
        if len(admissions) < min_admissions:
            continue
        for index, admission in enumerate(admissions):
            if index == 0:
                continue  # 第 1 次住院没有可用的既往记忆
            if drop_terminal and admission.died:
                continue
            units.append(
                EvalUnit(
                    subject_id=subject_id,
                    hadm_id=admission.hadm_id,
                    k=index + 1,
                    t_k=admission.admittime,
                    prior_hadm_ids=tuple(a.hadm_id for a in admissions[:index]),
                )
            )
    return units

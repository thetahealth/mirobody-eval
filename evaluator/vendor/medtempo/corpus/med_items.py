"""出院小结用药段 → 一条条用药（成分 + 剂量），接 `reconciliation.reconcile`。

**药名归一在本地做，不在线查。** 用药段里抽出来的字符串来自 credentialed 病历，拿去调任何
外部接口都算外传。反过来：把 RxNorm 的全部成分名单（NIH 公开数据，与病人无关）下载下来，
在数据所在的机器上本地匹配。

**只认成分级（RxNorm IN）**："Metoprolol Succinate XL" 与 "Metoprolol Tartrate" 在成分级
是同一种药——盐型、缓释剂型不同不是换药，换剂量才是，而剂量另有一维。§8.4 要的就是成分级匹配。

匹配规则刻意简单：药名段（第一个数字之前的那截）里，从开头起取**最长的、整词对齐的**成分名
或别名（单成分商品名 Lasix → furosemide、精确成分 metoprolol succinate → metoprolol、RxNorm
同义词）。不做模糊匹配——**宁可漏掉，不要认错**：认错一个药会把"没换药"判成"换药"，直接污染
替代真值。同理，一个别名若在公开词表里指向两个不同成分，它本身就不确定，整个不收。

**但漏掉也会造假**：入院用药里认不出的那条若正是上次出院带的药（换成了商品名），丢掉它就把
"继续用"变成了"停了"，凭空多一个 superseded。所以**认不出的条目不能静默丢弃了事**：
一侧有任何一条认不出，这个单元的核对真值就不成立（`fully_recognized`）。
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from evaluator.vendor.medtempo.corpus.reconciliation import MedicationEntry, first_by_rxcui, judge_prior
from evaluator.vendor.medtempo.corpus.rxnorm import Ingredient
from evaluator.vendor.medtempo.schema import GoldValidity

#: 编号行："1. Metformin…" / "2) Aspirin…"。MIMIC 的用药段基本都是编号清单。
_ENUMERATED = re.compile(r"^\s*\d{1,3}\s*[.)]\s+(.*\S)\s*$")

#: 剂量：数字（可带小数、可是 5-325 这种复方写法）+ 单位。只取第一个。
_DOSE = re.compile(
    r"(\d+(?:\.\d+)?(?:\s*[-/]\s*\d+(?:\.\d+)?)*)\s*"
    r"(mg|mcg|g|gram|grams|units?|meq|ml|%|tab|tablets?|cap|capsules?|puffs?|drops?)\b",
    re.IGNORECASE,
)

_WORD = re.compile(r"[a-z0-9]+")

#: 词表 JSON 的分组：IN 是成分本身，其余是指向某个成分的别名。BN 单成分商品名、BN_RETIRED
#: 已退役的单成分商品名（MIMIC 覆盖 2008–2019，那时的商品名不少已不在现行清单）、PIN 精确成分
#: （盐型等）、SY 成分/精确成分的 RxNorm 同义词
ALIAS_GROUPS = ("BN", "BN_RETIRED", "PIN", "SY")
LEXICON_GROUPS = ("IN", *ALIAS_GROUPS)

#: 成分名最长取几个词。超过的全是化学名，药名段里不会出现。
MAX_NAME_WORDS = 6


def _words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def name_key(name: str) -> tuple[str, ...]:
    """名字在词表里的键（小写、只留字母数字的词序列）。"""
    return tuple(_words(name))


def _name_span(drug_text: str) -> str:
    """第一个数字之前那截：剂量和用法里的词不参与匹配。"""
    return re.split(r"\d", drug_text, maxsplit=1)[0]


class IngredientLexicon:
    """RxNorm 成分名的本地词表。键是归一化后的词序列，值是成分。

    `aliases` 是（别名, 它指向的成分）对，可以重复出现同一个别名——这正是要检出的歧义。
    """

    def __init__(
        self,
        ingredients: list[Ingredient],
        aliases: Iterable[tuple[str, Ingredient]] = (),
    ) -> None:
        self._by_words: dict[tuple[str, ...], Ingredient] = {}
        # 成分名之间同名多 rxcui 取第一个：RxNorm 里这是同一物质的重复概念（如 camphor），
        # 两侧核对都取到同一个 rxcui，不会造成换药假象
        for ingredient in ingredients:
            key = name_key(ingredient.name)
            if 0 < len(key) <= MAX_NAME_WORDS:
                self._by_words.setdefault(key, ingredient)

        candidates: dict[tuple[str, ...], dict[str, Ingredient]] = {}
        for name, ingredient in aliases:
            key = name_key(name)
            # 别名与成分名撞词时以成分为准
            if 0 < len(key) <= MAX_NAME_WORDS and key not in self._by_words:
                candidates.setdefault(key, {}).setdefault(ingredient.rxcui, ingredient)
        #: 指向不止一个成分而不收的别名个数
        self.ambiguous = 0
        for key, by_rxcui in candidates.items():
            if len(by_rxcui) == 1:
                self._by_words[key] = next(iter(by_rxcui.values()))
            else:
                self.ambiguous += 1

    @classmethod
    def from_json(cls, path: Path) -> IngredientLexicon:
        """读 `scripts/build_ingredient_lexicon.py` 的产物（结构见该脚本文档）。

        `BN_RETIRED`、`PIN`、`SY` 是后加的：没有这些键的旧词表照常读，等于这几组为空。
        不认识的键报错——多出来的名字来源不能被悄悄忽略。
        """
        payload = json.loads(path.read_text(encoding="utf-8"))
        unknown = set(payload) - set(LEXICON_GROUPS)
        if unknown:
            raise ValueError(f"词表含未知的分组：{sorted(unknown)}")
        aliases = [
            (entry["name"], Ingredient(**entry["ingredient"]))
            for group in ALIAS_GROUPS
            for entry in payload.get(group, [])
        ]
        return cls([Ingredient(rxcui=r["rxcui"], name=r["name"]) for r in payload["IN"]], aliases)

    def __len__(self) -> int:
        return len(self._by_words)

    def __contains__(self, key: tuple[str, ...]) -> bool:
        return key in self._by_words

    def _longest_key(self, text: str) -> tuple[str, ...] | None:
        words = _words(text)
        for length in range(min(len(words), MAX_NAME_WORDS), 0, -1):
            if tuple(words[:length]) in self._by_words:
                return tuple(words[:length])
        return None

    def _longest(self, text: str) -> Ingredient | None:
        key = self._longest_key(text)
        return self._by_words[key] if key is not None else None

    def match(self, drug_text: str) -> Ingredient | None:
        """从药名段开头起，取最长的整词成分名。"""
        return self._longest(_name_span(drug_text))

    def resolve_rxcui(self, name: str) -> str | None:
        """智能体写的成分名 → 成分 rxcui（`evaluation.metrics.IngredientResolver`）。

        先按整个名字精确查（成分名本身带数字的只能这样认，如 "polyethylene glycol 3350"——
        `match` 会在第一个数字处截断当剂量）；查不到再走解析病历用药段的同一条规则（`match`），
        所以模型写 "Metoprolol Succinate 50 mg" 与小结里写的落到同一个成分。"""
        ingredient = self._by_words.get(name_key(name)) or self.match(name)
        return ingredient.rxcui if ingredient is not None else None

    def lookup(self, key: tuple[str, ...]) -> Ingredient | None:
        """按归一化词序列（`name_key`）查成分。给合成版质检扫小结正文用（`synth.writer`）。"""
        return self._by_words.get(key)

    def mentions(self, text: str) -> frozenset[str]:
        """正文里任意位置出现的成分（rxcui）：每个起点上 1…`MAX_NAME_WORDS` 个词的窗口逐一查词表，命中的全收。
        与 `match` 不同，它不只看药名段开头——门诊记录、医嘱、小结正文里药名出现在句中。给新开药可追溯性
        （`corpus.traceability`）用。"""
        words = _words(text)
        found: set[str] = set()
        for start in range(len(words)):
            for length in range(1, MAX_NAME_WORDS + 1):
                ingredient = self._by_words.get(tuple(words[start:start + length]))
                if ingredient is not None:
                    found.add(ingredient.rxcui)
        return frozenset(found)

    def matched_name(self, drug_text: str) -> tuple[str, ...] | None:
        """`match` 命中的是词表里哪个名字（归一化词序列）。比较两版词表时用来判断命中是否
        来自新增的名字。"""
        return self._longest_key(_name_span(drug_text))

    def has_second_ingredient(self, drug_text: str) -> bool:
        """复方写法（"Hydrocodone-Acetaminophen"）：`match` 只认出第一个成分。
        只量化这个误差，不在这里修——复方怎么进成分级核对是设计问题。"""
        first = self.match(drug_text)
        parts = re.split(r"[-/]", _name_span(drug_text))[1:]
        return first is not None and any(
            (other := self._longest(part)) is not None and other.rxcui != first.rxcui
            for part in parts
        )


def ingredient_names(path: Path) -> dict[str, str]:
    """成分 rxcui → 成分名，读 `IngredientLexicon.from_json` 同一份产物。别名指向的成分也收。"""
    payload = json.loads(path.read_text(encoding="utf-8"))
    unknown = set(payload) - set(LEXICON_GROUPS)
    if unknown:
        raise ValueError(f"词表含未知的分组：{sorted(unknown)}")
    names = {r["rxcui"]: r["name"] for r in payload["IN"]}
    for group in ALIAS_GROUPS:
        for entry in payload.get(group, []):
            names.setdefault(entry["ingredient"]["rxcui"], entry["ingredient"]["name"])
    return names


@dataclass(frozen=True)
class ParsedItem:
    text: str
    ingredient: Ingredient | None
    dose: str | None


def enumerated_blocks(section_text: str) -> tuple[str, list[str]]:
    """用药段切成（编号前的说明文字, 每条药一块）。一块 = 编号行（去掉编号）+ 其后的续行
    （"RX *... Disp #30" 之类）。证据单元要用整块，药名与剂量只从首行解析。"""
    preamble: list[str] = []
    blocks: list[list[str]] = []
    for line in section_text.splitlines():
        match = _ENUMERATED.match(line)
        if match:
            blocks.append([match.group(1)])
        elif blocks:
            blocks[-1].append(line)
        else:
            preamble.append(line)
    return "\n".join(preamble).strip(), ["\n".join(b).strip() for b in blocks]


def enumerated_items(section_text: str) -> list[str]:
    """用药段里的编号行。非编号行（如"清单准确完整"这类说明句）不算药。"""
    return [block.splitlines()[0] for block in enumerated_blocks(section_text)[1]]


def parse_dose(text: str) -> str | None:
    match = _DOSE.search(text)
    if match is None:
        return None
    amount = re.sub(r"\s+", "", match.group(1))
    return f"{amount} {match.group(2).lower()}"


def parse_items(section_text: str, lexicon: IngredientLexicon) -> list[ParsedItem]:
    return [
        ParsedItem(text=item, ingredient=lexicon.match(item), dose=parse_dose(item))
        for item in enumerated_items(section_text)
    ]


def fully_recognized(items: list[ParsedItem]) -> bool:
    """非空且每条都认出了成分。只有两侧都满足，核对真值才不含"认不出 → 当成停药"的假标签。"""
    return bool(items) and all(i.ingredient is not None for i in items)


def to_entries(items: list[ParsedItem]) -> tuple[MedicationEntry, ...]:
    """只收认得出成分的条目。调用方须先用 `fully_recognized` 决定这一侧能不能用。"""
    return tuple(
        MedicationEntry(rxcui=i.ingredient.rxcui, name=i.ingredient.name, dose=i.dose)
        for i in items
        if i.ingredient is not None
    )


def medication_validity(
    prior: Mapping[str, MedicationEntry],
    admission_items: list[ParsedItem] | None,
) -> dict[str, GoldValidity]:
    """既往用药证据单元（unit_id → 用药：出院带药条目，或住院医嘱 `dose=None`）在 t_k 的有效状态，按第 k 次
    入院核对逐条、成分级判（`judge_prior`）。

    `admission_items` 为 None = 第 k 次没有入院用药段，什么都判不了，返回空（全部落到
    unknowable）。有段但不完整时按规则 B：缺席记 unknowable（见 `reconcile`）。
    """
    if admission_items is None:
        return {}
    current = first_by_rxcui(to_entries(admission_items))
    complete = fully_recognized(admission_items)
    return {unit_id: judge_prior(entry, current, admission_complete=complete)
            for unit_id, entry in prior.items()}

"""配置的唯一加载源。

配置走 TOML 而非 YAML，是为了用 stdlib `tomllib` 解析、保住"评分核心零依赖"。
解析一律严格：认不出的键、非法的时长写法直接报错，不静默跳过、不回退默认值。
"""

from __future__ import annotations

import dataclasses
import json
import re
import tomllib
import types
import typing
from dataclasses import dataclass
from datetime import timedelta
from enum import StrEnum
from functools import cache
from pathlib import Path
from typing import Final

from evaluator.vendor.medtempo.paths import CONFIG_DIR
from evaluator.vendor.medtempo.schema import SourceTier


class ConfigError(ValueError):
    """配置文件内容非法。"""


_UNIT_SECONDS: Final[dict[str, int]] = {"h": 3600, "d": 86400}

#: 有效期写成 unbounded 表示"不自动过期，只能被显式否定或替代"。
UNBOUNDED: Final = "unbounded"


def parse_duration(raw: str) -> timedelta | None:
    """`"30d"` / `"12h"` / `"unbounded"` → `timedelta` 或 `None`（None = 不设有效期）。"""
    if raw == UNBOUNDED:
        return None
    if len(raw) < 2 or raw[-1] not in _UNIT_SECONDS or not raw[:-1].isdigit():
        raise ConfigError(f"非法时长写法 {raw!r}：应为 <正整数><h|d> 或 {UNBOUNDED!r}")
    amount = int(raw[:-1])
    if amount <= 0:
        raise ConfigError(f"时长必须为正：{raw!r}")
    return timedelta(seconds=amount * _UNIT_SECONDS[raw[-1]])


@dataclass(frozen=True)
class SourceTiers:
    """来源分级。数字越大越可信。"""

    rank: dict[str, int]
    refuting_min_tier: int

    def rank_of(self, source: str) -> int:
        try:
            return self.rank[source]
        except KeyError:
            raise ConfigError(f"未知来源 {source!r}；已登记的来源：{sorted(self.rank)}") from None

    def is_refuting_source(self, source: str) -> bool:
        """该来源是否够格作为"本次证据已否定既往结论"的依据（设计文档 §8.3）。"""
        return self.rank_of(source) >= self.refuting_min_tier


@dataclass(frozen=True)
class ValidityHorizons:
    """有效期表。每条都是临床假设，整表进数据卡与论文附录。"""

    lab_default: timedelta | None
    lab_by_analyte: dict[str, timedelta | None]
    lab_relative_threshold: float
    medication_policy: str
    problem_chronic: timedelta | None
    problem_acute: timedelta | None
    allergy_default: timedelta | None

    def for_lab(self, analyte: str) -> timedelta | None:
        """未登记的分析物回落到 default——这是表的语义，不是静默兜底。"""
        return self.lab_by_analyte.get(analyte, self.lab_default)


@dataclass(frozen=True)
class RunConfig:
    """单元执行的运行参数。各臂必须一致，否则跨臂不可比。"""

    max_recall_calls: int
    #: 单次 recall 返回的上限
    budget_tokens: int
    #: **整个单元累计**返回的上限。没有它，调用次数多的臂就能拿到更多证据，
    #: "同一预算下比较"是假的（2026-10-04 真实跑暴露）。
    unit_budget_tokens: int


#: 网关 `reasoning.effort` 认得的档位（OpenRouter 统一参数；各家映射到自己的推理预算）
REASONING_EFFORTS: Final = frozenset({"minimal", "low", "medium", "high"})


@dataclass(frozen=True)
class AgentConfig:
    """被测模型每次调用的输出参数（`[agent]`）。所有模型、所有臂用同一组值，否则跨模型不可比。"""

    #: 单次调用的输出上限。推理型模型的推理 token 也计入它
    max_tokens: int
    #: 推理强度，见 `REASONING_EFFORTS`
    reasoning_effort: str


@dataclass(frozen=True)
class BrowseConfig:
    """自主翻阅臂的参数。只这一臂用，所以不进各臂共用的 `RunConfig`。"""

    #: 每页证据条数
    page_size: int


class FillOrder(StrEnum):
    """不看 query 的臂（全上下文、两个 oracle）按什么方向装填证据（`[query_agnostic]`）。

    方向决定超预算时丢哪一头：正序丢最近的，倒序丢最早的（设计文档 §6.3）。两个 oracle 臂
    必须同向，否则 §7 的"只差一个比特"就多出一个比特。
    """

    #: 按 (record_time, unit_id) 从最早装起
    CHRONOLOGICAL = "chronological"
    #: 同一排序整体反转，从最新装起
    REVERSE_CHRONOLOGICAL = "reverse_chronological"


@dataclass(frozen=True)
class PresentationConfig:
    """第 k 次入院呈现信息的泄露规则（`configs/run.toml [presentation]`）。"""

    #: 小写、按词切开（连字符拆开）的写法；整词匹配
    medication_change_terms: tuple[tuple[str, ...], ...]


@dataclass(frozen=True)
class ReviewConfig:
    """医师抽检的抽样、审阅包与门④ 参数（`configs/review.toml`）。"""

    seed: int
    rate: float
    min_per_stratum: int
    max_per_stratum: int
    #: 审阅者名 → 打乱题序的种子。恰好两人（Cohen's κ 是两两之间的）。
    reviewer_seeds: dict[str, int]
    lab_results_shown: int
    min_kappa: float


def _load_toml(path: Path) -> dict:
    if not path.is_file():
        raise ConfigError(f"配置文件不存在：{path}")
    with path.open("rb") as fh:
        return tomllib.load(fh)


@cache
def load_source_tiers(config_dir: Path = CONFIG_DIR) -> SourceTiers:
    raw = _load_toml(config_dir / "source_tier.toml")
    rank = raw.get("rank")
    if not isinstance(rank, dict) or not rank:
        raise ConfigError("source_tier.toml 缺少非空的 [rank] 段")
    if not all(isinstance(v, int) for v in rank.values()):
        raise ConfigError("source_tier.toml 的 [rank] 取值必须是整数")
    # [rank] 必须与 SourceTier 逐一对上。这道校验同时挡住两件事：来源名打错字，
    # 以及 TOML 的表头陷阱（写在 [rank] 之后的顶层键会被静默吃进 rank 表里）。
    expected = {tier.value for tier in SourceTier}
    if set(rank) != expected:
        raise ConfigError(
            f"source_tier.toml 的 [rank] 与 SourceTier 不一致："
            f"多出 {sorted(set(rank) - expected)}，缺少 {sorted(expected - set(rank))}"
        )
    min_tier = raw.get("refuting_min_tier")
    if not isinstance(min_tier, int):
        raise ConfigError("source_tier.toml 缺少整数 refuting_min_tier")
    return SourceTiers(rank=dict(rank), refuting_min_tier=min_tier)


@cache
def load_run_config(config_dir: Path = CONFIG_DIR) -> RunConfig:
    raw = _load_toml(config_dir / "run.toml")
    recall = raw.get("recall", {})
    for key in ("max_calls", "budget_tokens", "unit_budget_tokens"):
        if not isinstance(recall.get(key), int) or recall[key] <= 0:
            raise ConfigError(f"run.toml 的 [recall].{key} 必须是正整数")
    if recall["unit_budget_tokens"] < recall["budget_tokens"]:
        raise ConfigError("单元预算不得小于单次 recall 预算，否则第一次调用就被腰斩")
    return RunConfig(
        max_recall_calls=recall["max_calls"],
        budget_tokens=recall["budget_tokens"],
        unit_budget_tokens=recall["unit_budget_tokens"],
    )


@cache
def load_agent_config(config_dir: Path = CONFIG_DIR) -> AgentConfig:
    table = _section(_load_toml(config_dir / "run.toml"), "agent",
                     {"max_tokens", "reasoning_effort"}, "run.toml")
    effort = table["reasoning_effort"]
    if effort not in REASONING_EFFORTS:
        raise ConfigError(
            f"run.toml 的 [agent].reasoning_effort 须为 {sorted(REASONING_EFFORTS)} 之一，收到 {effort!r}"
        )
    return AgentConfig(
        max_tokens=_positive_int(table["max_tokens"], "run.toml 的 [agent].max_tokens"),
        reasoning_effort=effort,
    )


@cache
def load_browse_config(config_dir: Path = CONFIG_DIR) -> BrowseConfig:
    raw = _load_toml(config_dir / "run.toml")
    browse = raw.get("browse")
    if not isinstance(browse, dict):
        raise ConfigError("run.toml 缺少 [browse] 段")
    page_size = browse.get("page_size")
    # bool 是 int 的子类：`page_size = true` 会被当成 1 静默放行。
    if not isinstance(page_size, int) or isinstance(page_size, bool) or page_size <= 0:
        raise ConfigError(f"run.toml 的 [browse].page_size 必须是正整数，收到 {page_size!r}")
    return BrowseConfig(page_size=page_size)


@cache
def load_presentation_config(config_dir: Path = CONFIG_DIR) -> PresentationConfig:
    raw = _load_toml(config_dir / "run.toml")
    table = _section(raw, "presentation", {"medication_change_terms"}, "run.toml")
    terms = table["medication_change_terms"]
    if not isinstance(terms, list) or not terms or not all(isinstance(t, str) for t in terms):
        raise ConfigError("run.toml 的 [presentation].medication_change_terms 必须是非空字符串列表")
    out = []
    for term in terms:
        words = tuple(re.findall(r"[a-z0-9]+", term.lower()))
        # 写成别的样子（大写、带连字符）会让人以为匹配区分这些，其实不区分——直接要求规范写法
        if not words or " ".join(words) != term:
            raise ConfigError(f"[presentation] 的写法须是小写、空格分词的规范形式：{term!r}")
        out.append(words)
    if len(set(out)) != len(out):
        raise ConfigError("[presentation].medication_change_terms 有重复")
    return PresentationConfig(medication_change_terms=tuple(out))


@dataclass(frozen=True)
class ShortcutConfig:
    """零推理捷径臂的字面规则（`configs/run.toml [shortcuts]`，`baselines/shortcuts.py`）。词与短语都是
    小写、按词切开的词序列（"d/c" 这种带斜杠 / 撇号的写法算一个词）。"""

    #: 照抄 + 停药正则：句子里有药名、又有这些停药词 → stop
    stop_words: tuple[tuple[str, ...], ...]
    #: 照抄 + 关键词：药名前后 `window` 个词内有这些否定 / 停用词 → stop
    negation_words: tuple[tuple[str, ...], ...]
    #: 照抄 + 最近一次提及：最近一句提到这种药的话里有这些词 → 仍在用（先于停用词判）
    resume_words: tuple[tuple[str, ...], ...]
    window: int
    #: 扫药名时不算药的词（化验分析物、生理物质）
    excluded_terms: tuple[tuple[str, ...], ...]


#: 捷径臂切词：小写字母数字，允许中间带斜杠 / 撇号（d/c、d/c'd、dc'd）
SHORTCUT_TOKEN: Final = re.compile(r"[a-z0-9]+(?:[/'][a-z0-9]+)*")


@cache
def load_shortcut_config(config_dir: Path = CONFIG_DIR) -> ShortcutConfig:
    raw = _load_toml(config_dir / "run.toml")
    keys = {"stop_words", "negation_words", "resume_words", "window", "excluded_terms"}
    table = _section(raw, "shortcuts", keys, "run.toml")

    def phrases(key: str) -> tuple[tuple[str, ...], ...]:
        values = table[key]
        if not isinstance(values, list) or not values or not all(
                isinstance(v, str) for v in values):
            raise ConfigError(f"run.toml 的 [shortcuts].{key} 必须是非空字符串列表")
        out = []
        for value in values:
            words = tuple(SHORTCUT_TOKEN.findall(value.lower()))
            if not words or " ".join(words) != value:
                raise ConfigError(f"[shortcuts].{key} 的写法须是小写、空格分词的规范形式：{value!r}")
            out.append(words)
        return tuple(dict.fromkeys(out))

    return ShortcutConfig(
        stop_words=phrases("stop_words"), negation_words=phrases("negation_words"),
        resume_words=phrases("resume_words"),
        window=_positive_int(table["window"], "run.toml 的 [shortcuts].window"),
        excluded_terms=phrases("excluded_terms"),
    )


@cache
def load_fill_order(config_dir: Path = CONFIG_DIR) -> FillOrder:
    raw = _load_toml(config_dir / "run.toml")
    section = raw.get("query_agnostic")
    if not isinstance(section, dict):
        raise ConfigError("run.toml 缺少 [query_agnostic] 段")
    if set(section) != {"fill_order"}:
        raise ConfigError(
            f"run.toml 的 [query_agnostic] 只认 fill_order 一个键，收到 {sorted(section)}"
        )
    raw_order = section["fill_order"]
    try:
        return FillOrder(raw_order)
    except ValueError:
        raise ConfigError(
            f"run.toml 的 [query_agnostic].fill_order 只能是 "
            f"{[o.value for o in FillOrder]}，收到 {raw_order!r}"
        ) from None


def _section(raw: dict, name: str, keys: set[str], file: str) -> dict:
    """取一个表，键必须恰好是 `keys`：多出的键多半是打错字，静默忽略就等于用了默认值。"""
    table = raw.get(name)
    if not isinstance(table, dict):
        raise ConfigError(f"{file} 缺少 [{name}] 段")
    if set(table) != keys:
        raise ConfigError(
            f"{file} 的 [{name}] 键不对：多出 {sorted(set(table) - keys)}，"
            f"缺少 {sorted(keys - set(table))}"
        )
    return table


def _positive_int(value: object, where: str) -> int:
    # bool 是 int 的子类，`= true` 会被当成 1 静默放行
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ConfigError(f"{where} 必须是正整数，收到 {value!r}")
    return value


@cache
def load_review_config(config_dir: Path = CONFIG_DIR) -> ReviewConfig:
    file = "review.toml"
    raw = _load_toml(config_dir / file)
    if set(raw) != {"sample", "package", "gate"}:
        raise ConfigError(f"{file} 的段应为 [sample] [package] [gate]，收到 {sorted(raw)}")
    sample = _section(raw, "sample", {"seed", "rate", "min_per_stratum", "max_per_stratum"}, file)
    package = _section(raw, "package", {"reviewer_seeds", "lab_results_shown"}, file)
    gate = _section(raw, "gate", {"min_kappa"}, file)

    seed = sample["seed"]
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ConfigError(f"{file} 的 [sample].seed 必须是整数")
    rate = sample["rate"]
    if not isinstance(rate, int | float) or isinstance(rate, bool) or not 0 < rate <= 1:
        raise ConfigError(f"{file} 的 [sample].rate 必须在 (0, 1]，收到 {rate!r}")
    floor = _positive_int(sample["min_per_stratum"], f"{file} 的 [sample].min_per_stratum")
    cap = _positive_int(sample["max_per_stratum"], f"{file} 的 [sample].max_per_stratum")
    if cap < floor:
        raise ConfigError(f"{file}：每层上限 {cap} 小于下限 {floor}")

    seeds = package["reviewer_seeds"]
    if not isinstance(seeds, dict) or len(seeds) != 2:
        raise ConfigError(f"{file} 的 [package].reviewer_seeds 必须恰好两位审阅者")
    for name, value in seeds.items():
        if not isinstance(value, int) or isinstance(value, bool):
            raise ConfigError(f"{file}：审阅者 {name!r} 的种子必须是整数")
    if len(set(seeds.values())) != 2:
        raise ConfigError(f"{file}：两位审阅者的种子相同，两份表题序会一模一样")

    min_kappa = gate["min_kappa"]
    if not isinstance(min_kappa, int | float) or isinstance(min_kappa, bool) or not (
        0 < min_kappa <= 1
    ):
        raise ConfigError(f"{file} 的 [gate].min_kappa 必须在 (0, 1]，收到 {min_kappa!r}")
    return ReviewConfig(
        seed=seed,
        rate=float(rate),
        min_per_stratum=floor,
        max_per_stratum=cap,
        reviewer_seeds=dict(seeds),
        lab_results_shown=_positive_int(
            package["lab_results_shown"], f"{file} 的 [package].lab_results_shown"
        ),
        min_kappa=float(min_kappa),
    )


@dataclass(frozen=True)
class CompareConfig:
    """多模型对照的分层、共同子集与 bootstrap 参数（`configs/compare.toml`）。"""

    #: k ≤ 它为"短"
    short_max_k: int
    #: k ≤ 它为"中"，其余为"长"
    medium_max_k: int
    subset_seed: int
    subset_size: int
    bootstrap_seed: int
    bootstrap_replicates: int
    #: 置信水平，(0, 1)
    bootstrap_level: float


@cache
def load_compare_config(config_dir: Path = CONFIG_DIR) -> CompareConfig:
    file = "compare.toml"
    raw = _load_toml(config_dir / file)
    if set(raw) != {"strata", "subset", "bootstrap"}:
        raise ConfigError(f"{file} 的段应为 [strata] [subset] [bootstrap]，收到 {sorted(raw)}")
    strata = _section(raw, "strata", {"short_max_k", "medium_max_k"}, file)
    subset = _section(raw, "subset", {"seed", "size"}, file)
    boot = _section(raw, "bootstrap", {"seed", "replicates", "level"}, file)
    short = _positive_int(strata["short_max_k"], f"{file} 的 [strata].short_max_k")
    medium = _positive_int(strata["medium_max_k"], f"{file} 的 [strata].medium_max_k")
    if medium <= short:
        raise ConfigError(f"{file}：medium_max_k {medium} 必须大于 short_max_k {short}")
    level = _number(boot["level"], f"{file} 的 [bootstrap].level")
    if not 0 < level < 1:
        raise ConfigError(f"{file} 的 [bootstrap].level 必须在 (0, 1)，收到 {level!r}")
    return CompareConfig(
        short_max_k=short,
        medium_max_k=medium,
        subset_seed=_int(subset["seed"], f"{file} 的 [subset].seed"),
        subset_size=_positive_int(subset["size"], f"{file} 的 [subset].size"),
        bootstrap_seed=_int(boot["seed"], f"{file} 的 [bootstrap].seed"),
        bootstrap_replicates=_positive_int(boot["replicates"], f"{file} 的 [bootstrap].replicates"),
        bootstrap_level=level,
    )


@dataclass(frozen=True)
class CoreSource:
    """正式题库的一个题源：已建好的题库、它的池、审阅结果所在的池目录（`work/<池>/review/`）。"""

    bank: str
    pool: str
    review: tuple[str, ...]


@dataclass(frozen=True)
class CoreSelectConfig:
    """正式题库的选题规则（`configs/core_select.toml`）。"""

    name: str
    per_bin: int
    #: 挑题顺序（k 分层名，须恰好是画像的五档）
    pick_order: tuple[str, ...]
    max_per_patient: int
    tie_seed: int
    sources: tuple[CoreSource, ...]
    #: 分项名 → 权重，合计为 1；只算列出的分项（分项名须在 `synth.core_select.FEATURES` 里）
    weights: dict[str, float]
    #: 每档答案 stop 占比上限（按真值条目）；None = 不设（v1 选题时没有这条约束）
    max_stop_share: float | None


#: 选题规则文件：v1 = synth_core200_v1 的规则（定稿、不改）；v2 = 重选的 synth_core200_v2
CORE_SELECT_FILES = ("core_select.toml", "core_select_v2.toml")


@cache
def load_core_select_config(file: str, config_dir: Path = CONFIG_DIR) -> CoreSelectConfig:
    if file not in CORE_SELECT_FILES:
        raise ConfigError(f"选题规则文件只认 {CORE_SELECT_FILES}，收到 {file!r}")
    raw = _load_toml(config_dir / file)
    if set(raw) != {"bank", "sources", "weights"}:
        raise ConfigError(f"{file} 的段应为 [bank] [[sources]] [weights]，收到 {sorted(raw)}")
    keys = {"name", "per_bin", "pick_order", "max_per_patient", "tie_seed"}
    bank_raw = raw.get("bank")
    if isinstance(bank_raw, dict) and "max_stop_share" in bank_raw:
        keys.add("max_stop_share")
    bank = _section(raw, "bank", keys, file)
    max_stop_share = None
    if "max_stop_share" in bank:
        max_stop_share = _number(bank["max_stop_share"], f"{file} 的 [bank].max_stop_share")
        if not 0 < max_stop_share < 1:
            raise ConfigError(f"{file} 的 [bank].max_stop_share 必须在 (0, 1)，收到 {max_stop_share!r}")
    sources = []
    for n, item in enumerate(_list(raw["sources"], f"{file} 的 [[sources]]")):
        where = f"{file} 的第 {n + 1} 个 [[sources]]"
        if not isinstance(item, dict) or set(item) != {"bank", "pool", "review"}:
            raise ConfigError(f"{where} 的键应为 bank / pool / review，收到 {item!r}")
        sources.append(CoreSource(bank=_string(item["bank"], where),
                                  pool=_string(item["pool"], where),
                                  review=_strings(item["review"], where)))
    if len({s.bank for s in sources}) != len(sources):
        raise ConfigError(f"{file} 的 [[sources]] 有重复的题库")
    weights_raw = raw["weights"]
    if not isinstance(weights_raw, dict) or not weights_raw:
        raise ConfigError(f"{file} 的 [weights] 必须是非空的表")
    weights = {}
    for key, value in weights_raw.items():
        weight = _number(value, f"{file} 的 [weights].{key}")
        if weight <= 0:
            raise ConfigError(f"{file} 的 [weights].{key} 必须为正，收到 {value!r}")
        weights[key] = weight
    if abs(sum(weights.values()) - 1.0) > 1e-9:
        raise ConfigError(f"{file} 的 [weights] 合计须为 1，收到 {sum(weights.values())!r}")
    order = _strings(bank["pick_order"], f"{file} 的 [bank].pick_order")
    if len(set(order)) != len(order):
        raise ConfigError(f"{file} 的 [bank].pick_order 有重复的档")
    return CoreSelectConfig(
        name=_string(bank["name"], f"{file} 的 [bank].name"),
        per_bin=_positive_int(bank["per_bin"], f"{file} 的 [bank].per_bin"),
        pick_order=order,
        max_per_patient=_positive_int(bank["max_per_patient"],
                                      f"{file} 的 [bank].max_per_patient"),
        tie_seed=_int(bank["tie_seed"], f"{file} 的 [bank].tie_seed"),
        sources=tuple(sources),
        weights=weights,
        max_stop_share=max_stop_share,
    )


@cache
def load_validity_horizons(config_dir: Path = CONFIG_DIR) -> ValidityHorizons:
    raw = _load_toml(config_dir / "validity_horizon.toml")
    lab = raw.get("lab_value", {})
    medication = raw.get("medication", {})
    problem = raw.get("problem", {})
    allergy = raw.get("allergy", {})
    policy = medication.get("policy")
    if not isinstance(policy, str):
        raise ConfigError("validity_horizon.toml 缺少 [medication].policy")
    threshold = lab.get("material_change", {}).get("relative_threshold")
    if not isinstance(threshold, int | float) or not 0 < threshold < 1:
        raise ConfigError("validity_horizon.toml 的 [lab_value.material_change].relative_threshold 必须在 (0,1)")
    return ValidityHorizons(
        lab_default=parse_duration(lab["default"]),
        lab_by_analyte={k: parse_duration(v) for k, v in lab.get("by_analyte", {}).items()},
        lab_relative_threshold=float(threshold),
        medication_policy=policy,
        problem_chronic=parse_duration(problem["chronic"]),
        problem_acute=parse_duration(problem["acute"]),
        allergy_default=parse_duration(allergy["default"]),
    )


# --------------------------------------------------------------------------------------
# 合成版 v3（`medtempo.synth`，configs/synth.toml + configs/synth_calibration.json）
# --------------------------------------------------------------------------------------


def _number(value: object, where: str) -> float:
    if not isinstance(value, int | float) or isinstance(value, bool):
        raise ConfigError(f"{where} 必须是数，收到 {value!r}")
    return float(value)


def _share(value: object, where: str) -> float:
    share = _number(value, where)
    if not 0 <= share <= 1:
        raise ConfigError(f"{where} 必须在 [0, 1]，收到 {value!r}")
    return share


def _string(value: object, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{where} 必须是非空字符串，收到 {value!r}")
    return value


def _int(value: object, where: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ConfigError(f"{where} 必须是整数，收到 {value!r}")
    return value


def _list(value: object, where: str) -> list:
    if not isinstance(value, list):
        raise ConfigError(f"{where} 必须是列表，收到 {value!r}")
    return value


def _parse(tp: object, value: object, where: str) -> object:
    """按类型注解严格解析 TOML / JSON 值：数 / 整数 / 字符串 / 布尔、`tuple[X, ...]`、定长
    `tuple[X, Y]`、`dict[str, X]`、`X | Y`、嵌套冻结 dataclass（键必须恰好是字段名，有默认值的字段
    可省）。认不出的类型、多出或缺少的键一律报错。"""
    origin = typing.get_origin(tp)
    if origin in (typing.Union, types.UnionType):
        args = typing.get_args(tp)
        if value is None:
            if type(None) in args:
                return None
            raise ConfigError(f"{where} 不能为空")
        errors = []
        for inner in (a for a in args if a is not type(None)):
            try:
                return _parse(inner, value, where)
            except ConfigError as exc:
                errors.append(str(exc))
        raise ConfigError(f"{where} 不是 {tp} 中的任何一种：{errors}")
    if origin is tuple:
        args = typing.get_args(tp)
        items = _list(value, where)
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_parse(args[0], v, f"{where}[{i}]") for i, v in enumerate(items))
        if len(items) != len(args):
            raise ConfigError(f"{where} 应有 {len(args)} 项，收到 {value!r}")
        return tuple(_parse(a, v, f"{where}[{i}]")
                     for i, (a, v) in enumerate(zip(args, items, strict=True)))
    if origin is dict:
        key_type, value_type = typing.get_args(tp)
        if key_type is not str or not isinstance(value, dict):
            raise ConfigError(f"{where} 必须是表，收到 {value!r}")
        return {k: _parse(value_type, v, f"{where}.{k}") for k, v in value.items()}
    if dataclasses.is_dataclass(tp):
        if not isinstance(value, dict):
            raise ConfigError(f"{where} 必须是表，收到 {value!r}")
        hints = typing.get_type_hints(tp)
        fields_ = {f.name: f for f in dataclasses.fields(tp)}
        required = {n for n, f in fields_.items() if f.default is dataclasses.MISSING
                    and f.default_factory is dataclasses.MISSING}
        unknown, missing = set(value) - set(fields_), required - set(value)
        if unknown or missing:
            raise ConfigError(f"{where} 的键不对：多出 {sorted(unknown)}，缺少 {sorted(missing)}")
        return tp(**{n: _parse(hints[n], v, f"{where}.{n}") for n, v in value.items()})
    if tp is float:
        return _number(value, where)
    if tp is int:
        return _int(value, where)
    if tp is str:
        return _string(value, where)
    if tp is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"{where} 必须是 true / false，收到 {value!r}")
        return value
    raise ConfigError(f"{where}：配置解析不支持的类型 {tp}")


#: 复杂度旋钮（docs/synth/框架设计.md §5）：名字 → 各键的 mimic 档取值（None = 由 [knob_mimic] 给）。
#: 非 mimic 档在 [knob_levels.<旋钮>] 里给，只许出现这里列出的键，没写的键取 mimic 档的值。
KNOB_FIELDS: Final[dict[str, dict[str, float | bool | None]]] = {
    "K1_history": {"max_stays": None, "deep_share": None},
    "K2_rhythm": {"fixed_interval_days": None, "min_interval_days": None, "interval_scale": 1.0},
    "K3_polypharmacy": {"single_disease": False, "list_scale": 1.0},
    "K4_change_density": {"scale": 1.0},
    "K5_repeat_linkage": {"once_per_drug": False, "linked_share": 1.0},
    "K6_in_stay": {"orders_mirror_discharge": False, "scale": 1.0},
    "K7_between_events": {"scale": 1.0},
    "K8_lab_change": {"scale": 1.0},
    "K9_volume": {"scale": 1.0},
    "K10_causal": {"visible_share": None},
    "K11_naming": {"variants": True, "unrecognized": True, "scale": 1.0},
    "K12_format": {"all_numbered": False, "scale": 1.0},
    "K13_redundancy": {"copy_share": None, "held_scale": 1.0},
    "K14_lateness": {"immediate": False, "scale": 1.0},
    "K15_outside_pharmacy": {"snapshot_share": None, "outside_share": None},
    "K16_corrections": {"share": None},
    "K17_formulary": {"share": None},
}
KNOB_LEVELS: Final = ("off", "low", "mimic", "high")
#: 取值可以是"不设"（None）的旋钮键：其余键的 off / low / high 取值必须与 mimic 档同类型
_OPTIONAL_KNOB_KEYS: Final = frozenset({"max_stays", "deep_share", "fixed_interval_days",
                                        "min_interval_days"})


@dataclass(frozen=True)
class Knobs:
    """各旋钮的档位与解析后的取值。"""

    levels: dict[str, str]
    values: dict[str, dict[str, float | bool | None]]

    def number(self, knob: str, key: str) -> float:
        value = self.values[knob][key]
        if not isinstance(value, int | float) or isinstance(value, bool):
            raise ConfigError(f"旋钮 {knob}.{key} 不是数：{value!r}")
        return float(value)

    def optional(self, knob: str, key: str) -> float | None:
        value = self.values[knob][key]
        return None if value is None else self.number(knob, key)

    def flag(self, knob: str, key: str) -> bool:
        value = self.values[knob][key]
        if not isinstance(value, bool):
            raise ConfigError(f"旋钮 {knob}.{key} 不是 true / false：{value!r}")
        return value


def resolve_knobs(levels: object, table: object, mimic: dict) -> Knobs:
    where = "synth.toml [knobs]"
    if not isinstance(levels, dict) or set(levels) != set(KNOB_FIELDS):
        raise ConfigError(f"{where} 必须恰好列出 {sorted(KNOB_FIELDS)}")
    if not isinstance(table, dict) or set(table) != set(KNOB_FIELDS):
        raise ConfigError("synth.toml [knob_levels] 必须给每个旋钮定义 off / low / high")
    mimic_values = {
        "K10_causal": {"visible_share": _share(mimic["K10_visible_share"],
                                               "synth.toml [knob_mimic].K10_visible_share")},
        "K13_redundancy": {"copy_share": _share(mimic["copy_share"],
                                                "synth.toml [knob_mimic].copy_share")},
        "K15_outside_pharmacy": {
            "snapshot_share": _share(mimic["K15_snapshot_share"],
                                     "synth.toml [knob_mimic].K15_snapshot_share"),
            "outside_share": _share(mimic["K15_outside_share"],
                                    "synth.toml [knob_mimic].K15_outside_share")},
        "K16_corrections": {"share": _share(mimic["K16_correction_share"],
                                            "synth.toml [knob_mimic].K16_correction_share")},
        "K17_formulary": {"share": _share(mimic["K17_interchange_share"],
                                          "synth.toml [knob_mimic].K17_interchange_share")},
    }
    values: dict[str, dict[str, float | bool | None]] = {}
    for knob, fields_ in KNOB_FIELDS.items():
        level = levels[knob]
        if level not in KNOB_LEVELS:
            raise ConfigError(f"{where}.{knob} 档位须是 {KNOB_LEVELS} 之一，收到 {level!r}")
        defined = table[knob]
        if not isinstance(defined, dict) or set(defined) != {"off", "low", "high"}:
            raise ConfigError(f"synth.toml [knob_levels.{knob}] 须恰好定义 off / low / high")
        resolved = {**fields_, **mimic_values.get(knob, {})}
        for name in ("off", "low", "high"):
            overrides = defined[name]
            at = f"synth.toml [knob_levels.{knob}].{name}"
            if not isinstance(overrides, dict) or set(overrides) - set(fields_):
                raise ConfigError(f"{at} 有未定义的键 {sorted(set(overrides) - set(fields_))}")
            parsed = {}
            for key, raw in overrides.items():
                if isinstance(resolved[key], bool):
                    if not isinstance(raw, bool):
                        raise ConfigError(f"{at}.{key} 须是 true / false")
                    parsed[key] = raw
                else:
                    parsed[key] = _number(raw, f"{at}.{key}")
                    if parsed[key] < 0:
                        raise ConfigError(f"{at}.{key} 不能为负")
            if name == level:
                resolved.update(parsed)
        values[knob] = resolved
    return Knobs(levels=dict(levels), values=values)


@dataclass(frozen=True)
class SynthCohortConfig:
    seed: int
    subject_base: int
    first_admit_year: tuple[int, int]
    max_attempts: int


@dataclass(frozen=True)
class SynthBounds:
    """画像抽样两端的物理界（画像不报 min / max）。"""

    stays_tail: int
    interval_days: tuple[float, float]
    los_days: tuple[float, float]
    age_years: tuple[float, float]
    note_delay_hours: tuple[float, float]
    lab_delay_hours: tuple[float, float]
    outpatient_rows: tuple[float, float]
    dx_per_stay: tuple[float, float]
    order_tail: int
    section_chars: tuple[float, float]
    list_items: tuple[float, float]


@dataclass(frozen=True)
class HabitualDrug:
    ingredient: str
    written: str
    fallback: str
    prior: float


@dataclass(frozen=True)
class Abbreviation:
    ingredient: str
    forms: tuple[str, ...]


@dataclass(frozen=True)
class CombinationSpec:
    first: str
    second: str
    generic: str
    brands: tuple[str, ...]
    share: float


@dataclass(frozen=True)
class CatalogConfig:
    max_templates: int
    #: 规格阶梯只留不超过最小规格这么多倍的规格
    max_strength_ratio: float
    other_pool_per_class: int
    #: 美国在售人用的判据：剂量表外的成分至少一个 SCD 的 RxNorm 属性 `market_property` 等于
    #: `market_value`；写法只用这些 SCD，换写法的品牌只取同样带这个属性的 SBD
    market_property: str
    market_value: str
    habitual: tuple[HabitualDrug, ...]
    abbreviations: tuple[Abbreviation, ...]
    combinations: tuple[CombinationSpec, ...]
    hospital_only: tuple[str, ...]


@dataclass(frozen=True)
class ReasonSpec:
    code: str
    title: str
    complaint: str
    weight: float
    effect: str
    actions: tuple[str, ...]
    imaging: str
    sex: str | None = None
    max_age: int | None = None
    #: 这次住院做的手术 / 有创操作（小结 Major Surgical or Invasive Procedure 段；之后的住院记进
    #: 手术史）。None = 没有
    procedure: str | None = None
    #: 入院查体与主诉相符的阳性体征（查体行标签 → 文字，覆盖默认的正常所见；没有的标签另加一行）
    exam: dict[str, str] | None = None
    #: 针对这次住院原因的住院医嘱（目标写法同 actions；每个目标开一种，不进出院带药）
    orders: tuple[str, ...] = ()


@dataclass(frozen=True)
class CodedTitle:
    code: str
    title: str


@dataclass(frozen=True)
class WeightedCode:
    code: str
    title: str
    weight: float
    #: 只给这个性别的病人（前列腺、乳腺……）；None = 不限
    sex: str | None = None
    #: 只给这次出院时在用这类药的病人（大类名或 "ingredient:成分名"）
    uses: str | None = None
    #: 只给有这个过敏的病人（[record].allergy_choices 之一）
    allergy: str | None = None
    #: 只给有这种慢病的病人
    chronic: str | None = None
    #: 只给入院年龄不低于这个数的病人
    min_age: int | None = None
    #: 只给这次入院效应是它的住院（[facts.effects] 的键）
    effect: str | None = None
    #: 只给这次住院有一次化验满足 "LOINC<值" / "LOINC>值" 的
    lab: str | None = None


@dataclass(frozen=True)
class Indication:
    """在用这类药 → 诊断里带上的适应证编码（`[[facts.indications]]`）。"""

    targets: tuple[str, ...]
    code: str
    title: str
    sex: str | None = None
    #: 有这种慢病时不加
    unless_chronic: str | None = None


@dataclass(frozen=True)
class ActionSpec:
    kind: str
    targets: tuple[str, ...]
    reason: str
    #: 已在用其中任一类药时不做这个处置
    skip_if: tuple[str, ...] = ()


@dataclass(frozen=True)
class CauseSpec:
    kind: str
    targets: tuple[str, ...]
    reason: str
    state: str
    value: tuple[float, float]
    evidence: str


@dataclass(frozen=True)
class RuleSpec:
    state: str
    stop: tuple[str, ...]
    reason: str
    evidence: str
    below: float | None = None
    above: float | None = None


#: 住院间一次变化在门诊留下的证据形态（`[change_evidence].forms`），按变化种类分组可用的形态
EVIDENCE_FORMS: Final = {
    "stop": ("stated", "self_report", "finding_intent", "class_reason", "pharmacy", "none"),
    "dose": ("stated", "self_report", "finding_intent", "pharmacy", "none"),
    "new": ("stated", "self_report", "pharmacy", "none"),
}
#: 干扰（门诊提到某药、但没有留下持续变化）的种类（`[change_evidence].distractors`）
DISTRACTORS: Final = ("considered", "held", "restarted", "declined")
#: 门诊正文里药名的写法（`[change_evidence].name_styles`）
NAME_STYLES: Final = ("generic", "ingredient", "variant", "abbreviation")
#: 句式表必须有的键与每个键可用的占位
PHRASE_SLOTS: Final = {
    "stated_stop": ("name", "drug"),
    "stated_dose_up": ("name", "old", "new"),
    "stated_dose_down": ("name", "old", "new"),
    "stated_new": ("name",),
    "self_report_stop": ("name", "drug", "date", "weeks", "why"),
    "self_report_dose": ("name", "old", "new", "date"),
    "self_report_new": ("name", "date"),
    "finding_intent_stop": ("finding", "date", "cls", "Cls"),
    "finding_intent_dose_up": ("finding", "date", "cls", "Cls"),
    "finding_intent_dose_down": ("finding", "date", "cls", "Cls"),
    "class_reason_stop": ("reason", "Reason", "cls", "Cls"),
    "pharmacy_header": ("date", "fills"),
    "pharmacy_item": ("drug", "fill", "supply"),
    "considered": ("name", "why"),
    "held_start": ("name", "days", "why"),
    "held_end": ("name", "days"),
    "held_one": ("name", "start", "end", "days", "why"),
    "restarted_one": ("name", "start", "end", "why"),
    "declined": ("name",),
}


@dataclass(frozen=True)
class PharmacySpec:
    """药房配药记录（`pharmacy` 形态）：供药天数、停药时断药的天数区间、同一份记录另列几种在用药。"""

    supply_days: tuple[int, ...]
    lapse_days: tuple[int, int]
    others: tuple[int, int]


@dataclass(frozen=True)
class ChangeEvidenceConfig:
    """住院之间的用药变化在门诊留下什么证据（`[change_evidence]`，每项理由写在 synth.toml）。

    按**间隔**分：有门诊记录的间隔（画像 between.outpatient_rows 里约 53%），K10 的 visible_share
    概率下门诊记下了变化，形态按 `forms[变化种类]` 的权重抽（`EVIDENCE_FORMS`）；再按 `distractors` 的
    概率加"提到某药但没有持续变化"的门诊记录。没有门诊记录的间隔整段只在处方变化里体现。"""

    #: stop / dose / new → 形态 → 权重
    forms: dict[str, dict[str, float]]
    #: 干扰种类 → 一个有门诊的间隔里出现一条的概率
    distractors: dict[str, float]
    #: 门诊正文里药名的写法 → 权重
    name_styles: dict[str, float]
    patient_reasons: tuple[str, ...]
    hold_reasons: tuple[str, ...]
    hold_days: tuple[int, int]
    restart_days: tuple[int, int]
    pharmacy: PharmacySpec
    #: 形态 / 干扰种类 → 门诊记录类型（omr 行名）
    note_types: dict[str, tuple[str, ...]]
    #: 句式表（键见 `PHRASE_SLOTS`）
    phrases: dict[str, tuple[str, ...]]
    #: "ingredient:<成分>" 或药理大类 → 药类的写法
    class_phrases: dict[str, str]


@dataclass(frozen=True)
class InterchangeSpec:
    """住院处方集替换（K17）：家用药命中 `targets`（"ingredient:" / "atc:" / 药理大类）之一、且不是
    `formulary` 那种成分时，住院医嘱换成 `formulary`（目录里的药键）的 `template` 写法、`strength` 规格。"""

    targets: tuple[str, ...]
    formulary: str
    template: int
    strength: int


@dataclass(frozen=True)
class RecordNoiseConfig:
    """记录层噪声的内容（概率在旋钮 K15–K17，`[knob_mimic]` / `[knob_levels]`）。"""

    #: 药房形态的变化证据行拆成一种药一行（`noise.split_pharmacy_rows`）
    split_pharmacy_rows: bool

    #: 院外配药（K15）：本院药房配药快照所在间隔至少多少天、落在间隔前多大比例里
    snapshot_min_interval_days: float
    snapshot_window: tuple[float, float]
    #: 更正 / 补记（K16）：更正录入在原记录之后几天（均匀取，且须在下次入院前入库）
    correction_days: tuple[int, int]
    #: 易混药名对（成分名，双向）
    confusable: tuple[tuple[str, str], ...]
    #: 更正行的记录类型与句式（占位：{date} 原记录日期、{type} 原记录类型、{wrong} / {right} 错 / 对的写法）
    correction_types: tuple[str, ...]
    correction_phrases: tuple[str, ...]
    #: 住院换药（K17）
    interchange: tuple[InterchangeSpec, ...]


def _record_noise(raw: object, where: str) -> RecordNoiseConfig:
    out = _parse(RecordNoiseConfig, raw, where)
    lo, hi = out.snapshot_window
    if not 0 <= lo < hi <= 1 or out.snapshot_min_interval_days <= 0:
        raise ConfigError(f"{where}：snapshot_window 须 0 ≤ 下 < 上 ≤ 1，snapshot_min_interval_days > 0")
    if not 1 <= out.correction_days[0] <= out.correction_days[1]:
        raise ConfigError(f"{where}.correction_days 须 1 ≤ 下 ≤ 上")
    for phrase in out.correction_phrases:
        if not {"{wrong}", "{right}"} <= set(re.findall(r"\{\w+\}", phrase)):
            raise ConfigError(f"{where}.correction_phrases 每句都要有 {{wrong}} 与 {{right}}：{phrase!r}")
    if not out.correction_types or not out.correction_phrases or not out.interchange:
        raise ConfigError(f"{where}：correction_types / correction_phrases / interchange 不能为空")
    return out


def _check_change_evidence(evidence: ChangeEvidenceConfig, where: str) -> None:
    if set(evidence.forms) != set(EVIDENCE_FORMS):
        raise ConfigError(f"{where}.forms 须恰好给 {sorted(EVIDENCE_FORMS)}")
    for group, weights in evidence.forms.items():
        unknown = set(weights) - set(EVIDENCE_FORMS[group])
        if unknown or any(w < 0 for w in weights.values()) or sum(weights.values()) <= 0:
            raise ConfigError(f"{where}.forms.{group}：形态只能是 {EVIDENCE_FORMS[group]}，"
                              f"权重非负且不全为 0（多了 {sorted(unknown)}）")
    if set(evidence.distractors) != set(DISTRACTORS) or not all(
            0 <= p <= 1 for p in evidence.distractors.values()):
        raise ConfigError(f"{where}.distractors 须恰好给 {DISTRACTORS} 各一个 [0, 1] 的概率")
    if not set(evidence.name_styles) <= set(NAME_STYLES) or "generic" not in evidence.name_styles:
        raise ConfigError(f"{where}.name_styles 只认 {NAME_STYLES}，且必须有 generic（兜底写法）")
    used = {f for weights in evidence.forms.values() for f in weights if f != "none"}
    missing = (used | set(DISTRACTORS)) - set(evidence.note_types)
    if missing or not all(evidence.note_types.values()):
        raise ConfigError(f"{where}.note_types 缺 {sorted(missing)} 或有空列表")
    if set(evidence.phrases) != set(PHRASE_SLOTS):
        raise ConfigError(f"{where}.phrases 须恰好给 {sorted(PHRASE_SLOTS)}，收到 "
                          f"{sorted(evidence.phrases)}")
    for key, templates in evidence.phrases.items():
        slots = {name: "x" for name in PHRASE_SLOTS[key]}
        for template in templates:
            try:
                template.format(**slots)
            except (KeyError, IndexError, ValueError) as exc:
                raise ConfigError(f"{where}.phrases.{key} 的 {template!r} 用了不认的占位：{exc}"
                                  ) from None
        if not templates:
            raise ConfigError(f"{where}.phrases.{key} 不能为空")
    lo, hi = evidence.hold_days
    r_lo, r_hi = evidence.restart_days
    p = evidence.pharmacy
    if not (0 < lo <= hi and 0 < r_lo <= r_hi and p.supply_days and min(p.supply_days) > 0
            and 0 < p.lapse_days[0] <= p.lapse_days[1] and 0 < p.others[0] <= p.others[1]
            and evidence.patient_reasons and evidence.hold_reasons):
        raise ConfigError(f"{where}：hold_days / restart_days / pharmacy 的区间须为正且下 ≤ 上，"
                          "原因列表非空")


#: 住院中处置 / 住院间前因的变化种类（ensure = 没有就新开、有就加量）
CHANGE_KINDS: Final = ("stop", "dose_up", "dose_down", "new", "ensure")
#: 前因能改的状态量（`*_to` 设到某值，`*_delta` 加一个量，`*_factor` 乘一个系数）
CAUSE_STATES: Final = ("egfr_to", "egfr_factor", "potassium_to", "sodium_to", "sbp_to",
                       "weight_delta", "a1c_to", "glucose_to", "inr_to", "hgb_delta", "none")
#: 前因 targets 里表示"任何药"的写法：同一种变化没有更具体的原因可选时才用它
ANY_DRUG: Final = "any"
#: 用药变化的种类（记录层"原因写没写进小结"按它取概率）
CHANGE_RECORD_KINDS: Final = ("new", "stop", "dose_up", "dose_down")
#: 背景编码的化验条件："<LOINC><|><值>"
LAB_CONDITION: Final = re.compile(r"(?P<loinc>[\d-]+)(?P<op>[<>])(?P<value>\d+(?:\.\d+)?)")


@dataclass(frozen=True)
class CkdStage:
    """CKD 分期编码：慢性 eGFR ≥ min_egfr 的最高一档。"""

    min_egfr: float
    code: str
    title: str


@dataclass(frozen=True)
class SurgeryChoice:
    title: str
    weight: float
    sex: str | None = None
    #: 只给有这种慢病的病人
    chronic: str | None = None


@dataclass(frozen=True)
class SurgicalHistoryConfig:
    none_share: float
    max_count: int
    choices: tuple[SurgeryChoice, ...]


@dataclass(frozen=True)
class FactsConfig:
    ipf_iterations: int
    ipf_tolerance: float
    admission_ratio: float
    prior_med_years: tuple[float, float]
    discharge_hours: tuple[int, int]
    baseline: dict[str, float | tuple[float, float]]
    reasons: tuple[ReasonSpec, ...]
    chronic_codes: dict[str, CodedTitle]
    #: CKD 按慢性 eGFR 分期编码（min_egfr 降序）
    ckd_stages: tuple[CkdStage, ...]
    #: 过敏原 → 不得在用的药（"ingredient:成分名" / 大类名）（C10）
    allergy_excludes: dict[str, tuple[str, ...]]
    #: 性别（F / M）→ 只给这种性别的药（C11）
    sex_specific: dict[str, tuple[str, ...]]
    surgical_history: SurgicalHistoryConfig
    secondary_codes: tuple[WeightedCode, ...]
    effects: dict[str, dict[str, tuple[float, float]]]
    recovery_at_discharge: float
    #: 第 2 次及以后的住院，已有慢病的编码再次记进诊断的概率
    chronic_dx_repeat: float
    #: 新开的药只在起始档的前这个比例里取规格（从小剂量起）；这些药不受此限
    new_start_fraction: float
    new_start_exempt: tuple[str, ...]
    #: 首次住院前就在用的药只在起始档的前这个比例里取
    initial_start_fraction: float
    #: 同时不开的大类组合
    exclusive_classes: tuple[tuple[str, ...], ...]
    #: 疗程用药：开始后按疗程天数停掉
    course_targets: tuple[str, ...]
    course_days: tuple[int, int]
    course_reason: str
    #: 只给有某种慢病的病人开的药（目标 → 慢病）
    drug_requires: dict[str, str]
    #: 有某种慢病时不开的药（慢病 → 目标）
    contraindications: dict[str, tuple[str, ...]]
    indications: tuple[Indication, ...]
    actions: dict[str, ActionSpec]
    causes: tuple[CauseSpec, ...]
    rules: tuple[RuleSpec, ...]



@dataclass(frozen=True)
class ReferenceRange:
    """一个 LOINC 分析物的成人参考范围（闭区间）。单位必须逐字是 `units` 之一，否则拒判。
    出处不分性别的，两个性别同一区间。"""

    loinc: str
    units: tuple[str, ...]
    female: tuple[float, float]
    male: tuple[float, float]
    #: `[labs.sources]` 里的出处键
    source: str

    def for_sex(self, sex: str) -> tuple[float, float]:
        if sex == "F":
            return self.female
        if sex == "M":
            return self.male
        raise ConfigError(f"认不出的性别 {sex!r}：参考范围只分 F / M")


@dataclass(frozen=True)
class AnalyteSpec:
    loinc: str
    label: str
    unit: str
    #: 生成方式：状态量名，或 "dist"（病人基线 ~ N(mean, sd)，每次测量加 noise）
    source: str
    decimals: int
    noise: float
    #: 同一次住院 / 门诊内共享的相对偏离（对数尺度标准差）
    stay_sd: float
    range: tuple[float, float]
    mean: float | None = None
    sd: float | None = None


#: 从状态读的分析物来源
ANALYTE_STATES: Final = ("sodium", "potassium", "bicarbonate", "bun", "creatinine", "egfr",
                         "glucose", "wbc", "hgb", "hct", "a1c", "inr", "bnp", "troponin", "alt",
                         "ast", "dist")


@dataclass(frozen=True)
class _LabsHead:
    inpatient_every_days: float
    inpatient_max_draws: int
    ed_share: float
    ed_hours: tuple[float, float]
    outpatient_draw_share: float
    panels: dict[str, tuple[str, ...]]
    extras: dict[str, tuple[str, ...]]
    occasional: dict[str, float]


@dataclass(frozen=True)
class SynthLabsConfig:
    inpatient_every_days: float
    inpatient_max_draws: int
    ed_share: float
    ed_hours: tuple[float, float]
    outpatient_draw_share: float
    panels: dict[str, tuple[str, ...]]
    extras: dict[str, tuple[str, ...]]
    #: 偶尔加查：附加组名 → 每次抽血加查的概率
    occasional: dict[str, float]
    analytes: dict[str, AnalyteSpec]
    reference: dict[str, ReferenceRange]
    #: 出处键 → 出处全文
    sources: dict[str, str]


@dataclass(frozen=True)
class OutpatientConfig:
    rows_per_visit: tuple[int, int]
    items: tuple[str, ...]


@dataclass(frozen=True)
class NoteAbsenceConfig:
    """小结缺失的分布：一位病人一条"无小结的年界"，其后住院不出小结；其余病人每次住院按覆盖率独立抽。

    MIMIC-IV-Note 的发布只到约 2020 年（画像 meta：2020 年后覆盖 1.6%），所以"2020 年后没有小结"
    是发布范围造成的系统性缺失、不是随机丢——按病人抽一个年界复现它。`era_share` 是病人里带年界的
    比例；`coverage` 是其余病人每次住院出小结的概率。两者合起来使每次住院平均覆盖率对齐画像
    （meta.full_cohort：小结篇数 / 住院次数 ≈ 64%），由 `scripts/synth_visibility.py` 校准。"""

    #: 带"无小结年界"的病人比例
    era_share: float
    #: 年界在这个病人的住院年份区间里均匀取：年界之后住院不出小结
    #: 其余病人每次住院出小结的概率
    coverage: float


@dataclass(frozen=True)
class RecordConfig:
    nonnumbered_styles: tuple[str, ...]
    #: 一次用药变化的原因写进小结的概率（键：new / dose_up / dose_down / stop）
    reason_documented: dict[str, float]
    allergy_choices: tuple[str, ...]
    allergy_none_share: float
    dispositions: tuple[str, ...]
    conditions: tuple[str, ...]
    #: 主诉含 `confusion_complaints` 任一词的住院，出院状况从这里取
    conditions_confused: tuple[str, ...]
    confusion_complaints: tuple[str, ...]
    family_history: tuple[str, ...]
    narrative_sections: tuple[str, ...]
    course_subsections: tuple[str, ...]
    #: 记录层专门渲染的段标题（长尾段不再重复它们）
    rendered_headings: tuple[str, ...]
    #: 长尾段的类别 → 标题关键词（整词匹配，按顺序取第一个命中的类别；都不命中归 course）
    tail_categories: dict[str, tuple[str, ...]]
    #: 长尾段正文的模板（instructions）
    tail_text: dict[str, tuple[str, ...]]
    #: 既往史类长尾段（psychiatric / oncologic / substance）从诊断里取哪些 ICD-10 编码前缀
    history_codes: dict[str, tuple[str, ...]]
    #: 不写进小结病史 / 出院诊断正文的编码前缀（状态、就诊、外因编码）
    history_excluded_prefixes: tuple[str, ...]
    #: 小结里列几条慢病以外的其他诊断（病史、出院诊断、交给模型的事实同一份）
    other_conditions_max: int
    #: 出院指导长尾段：手术护理类 / 返诊指征类的标题词（整词）
    surgical_instruction_words: tuple[str, ...]
    return_instruction_words: tuple[str, ...]



@dataclass(frozen=True)
class OrdersConfig:
    entry_lag_hours: tuple[float, float]
    routes: tuple[str, ...]
    #: 一次住院的医嘱里至多出现其中一种的成分组（成分名）
    exclusive: tuple[tuple[str, ...], ...]
    #: 补足医嘱时只在感染住院 / 有手术操作的住院加的药（目标写法同 [facts.actions].targets）
    infection_only: tuple[str, ...]
    procedure_only: tuple[str, ...]
    #: 补足医嘱时从不随机加的药（解救用药：只随住院原因的医嘱出现）
    never_extra: tuple[str, ...]
    #: 补电解质 / 葡萄糖的医嘱只给化验满足条件的住院（目标 → "LOINC<值"）
    lab_requires: dict[str, str]


@dataclass(frozen=True)
class SynthLlmConfig:
    base_url: str
    api_key_var: str
    #: 写叙述段的模型（≥ 2 个不同家族），按病人随机分配（`synth.writer.writer_for`，种子 [cohort].seed）
    writers: tuple[str, ...]
    #: 模型 → 推理强度（网关的 reasoning.effort，`REASONING_EFFORTS` 之一）；没列的不传
    writer_reasoning: dict[str, str]
    max_tokens: int
    temperature: float
    prompt_version: str
    max_attempts: int
    workers: int
    #: 叙述段的目标字数 = 目标字符数 / chars_per_word × length_scale；长段按 paragraph_words 一段
    #: 拆成段落数组让模型写
    chars_per_word: float
    length_scale: float
    paragraph_words: int
    #: 交给模型的用药变化（门诊间 / 住院中各一份）至多几条
    max_changes_listed: int


@dataclass(frozen=True)
class SynthReviewConfig:
    """优质题目的临床合理性复核（LLM 审阅者，`synth/review.py`）。"""

    model: str
    max_tokens: int
    temperature: float
    prompt_version: str
    workers: int
    #: 推理强度（low / medium / high；网关的 reasoning.effort）
    reasoning_effort: str
    #: 量表维度 → 给审阅者看的评分要求（每个维度 1–5 分）
    dimensions: dict[str, str]
    #: 分数锚点（"1" … "5" → 含义）
    anchors: dict[str, str]
    #: 一道题（第 k 次住院）通过：最近 recent_stays 次住院每个维度 ≥ min_score、第 1…k 次每个维度
    #: ≥ floor_score、全部分数平均 ≥ min_mean
    min_score: int
    floor_score: int
    recent_stays: int
    min_mean: float


@dataclass(frozen=True)
class QualityConfig:
    """优质题目的判据与挑题配额（`[quality]`，每条的理由写在 synth.toml）。"""

    min_outdated: int
    require_f1: bool
    require_traceable_labs: bool
    #: LOINC → validity_horizon.toml [lab_value.by_analyte] 的键（没列的用默认有效期）
    lab_horizon_keys: dict[str, str]
    #: 候选病人：从第几号起、生成多少位（事实层零 LLM）
    candidate_start: int
    candidate_patients: int
    #: 挑题目标（留余量）与"够数"线
    target: int
    min_good: int
    max_per_patient: int
    #: 每个 k 分层至少占目标的这个比例（其余按画像 cohort.unit_k 的构成分）
    min_bin_share: float
    #: 多样性下限：每个要覆盖的药理大类 / 记录噪声 / 变化种类至少出现在这么多道题里
    min_class_questions: int
    min_noise_questions: int
    min_kind_questions: int
    #: 要覆盖的药理大类（[med_classes] 的键）
    classes: tuple[str, ...]
    #: 近端可用性：该题最近一次可见出院带药里至少这么多条在 t_k 已过时；没有可见的出院带药直接淘汰
    #: （照抄基线引用的就是这份清单，清单不存在或全有效，这道题考不到"上次带的药这次还算不算"）
    proximal_min_outdated: int
    #: 题库级公平性：停药题占全部题的比例下限（标准答案里至少一条 stop 的题）
    min_stop_questions_share: float
    #: 题库级公平性：零推理基线 copy-last-discharge 在新题库上的用药 F1 上限
    max_copy_f1: float
    #: 题库级硬门槛：每个零推理捷径臂（`baselines/shortcuts.py` 的 SHORTCUT_ARMS，含照抄）的用药 F1 上限
    max_shortcut_f1: float
    review: SynthReviewConfig


@dataclass(frozen=True)
class SynthConfig:
    cohort: SynthCohortConfig
    knobs: Knobs
    #: [knob_levels] 与 [knob_mimic] 原表（消融时换档：`resolve_knobs(新档位, knob_table, knob_mimic)`）
    knob_table: dict
    knob_mimic: dict
    bounds: SynthBounds
    catalog: CatalogConfig
    facts: FactsConfig
    #: 住院之间一次变化在门诊留下什么证据（`[change_evidence]`）
    change_evidence: ChangeEvidenceConfig
    #: 记录层噪声（院外配药、更正 / 补记、住院换药；`synth/noise.py`）
    record_noise: RecordNoiseConfig
    labs: SynthLabsConfig
    outpatient: OutpatientConfig
    record: RecordConfig
    #: 小结缺失的分布（`[note_absence]`）
    note_absence: NoteAbsenceConfig
    orders: OrdersConfig
    llm: SynthLlmConfig
    hard_cap_usd: float
    stop_at_usd: float
    #: 正文扫药名时不算药的成分名（化验分析物 / 生理物质）
    qc_analyte_terms: tuple[str, ...]
    #: 叙述段一句话里最多提几种药（超过判"清单式列举"不过）
    qc_max_drugs_per_sentence: int
    quality: QualityConfig


def _synth_labs(raw: dict, file: str) -> SynthLabsConfig:
    labs = dict(raw)
    references = _list(labs.pop("reference", None), f"{file} [[labs.reference]]")
    analytes = _list(labs.pop("analytes", None), f"{file} [[labs.analytes]]")
    sources = labs.pop("sources", None)
    if not isinstance(sources, dict) or not sources:
        raise ConfigError(f"{file} [labs.sources] 必须是非空表")
    for key, text in sources.items():
        _string(text, f"{file} [labs.sources].{key}")
    by_loinc: dict[str, AnalyteSpec] = {}
    for n, entry in enumerate(analytes):
        spec = _parse(AnalyteSpec, entry, f"{file} [[labs.analytes]][{n}]")
        if spec.source not in ANALYTE_STATES:
            raise ConfigError(f"{file} 分析物 {spec.loinc} 的 source 须是 {ANALYTE_STATES} 之一")
        if (spec.source == "dist") != (spec.mean is not None and spec.sd is not None):
            raise ConfigError(f"{file} 分析物 {spec.loinc}：source = dist 时（且仅此时）给 mean / sd")
        if spec.loinc in by_loinc:
            raise ConfigError(f"{file} 分析物 LOINC {spec.loinc} 重复")
        by_loinc[spec.loinc] = spec
    reference: dict[str, ReferenceRange] = {}
    for n, entry in enumerate(references):
        where = f"{file} [[labs.reference]][{n}]"
        if not isinstance(entry, dict) or set(entry) not in (
            {"loinc", "units", "low", "high", "source"},
            {"loinc", "units", "female", "male", "source"},
        ):
            raise ConfigError(f"{where} 键应为 loinc / units / source 加 low / high 或 female / male")
        loinc = _string(entry["loinc"], where)
        if loinc in reference:
            raise ConfigError(f"{where}：LOINC {loinc} 重复")
        if "low" in entry:
            female = male = (_number(entry["low"], where), _number(entry["high"], where))
        else:
            female, male = (tuple(_number(v, where) for v in _list(entry[sex], where))
                            for sex in ("female", "male"))
        for bounds in (female, male):
            if len(bounds) != 2 or not bounds[0] < bounds[1]:
                raise ConfigError(f"{where}：区间须是 [下限, 上限] 且下限 < 上限")
        if entry["source"] not in sources:
            raise ConfigError(f"{where}：出处 {entry['source']!r} 不在 [labs.sources] 里")
        units = tuple(_string(u, where) for u in _list(entry["units"], where))
        if loinc not in by_loinc or by_loinc[loinc].unit not in units:
            raise ConfigError(f"{where}：LOINC {loinc} 不在分析物表里，或单位与分析物表对不上")
        reference[loinc] = ReferenceRange(loinc, units, female, male, entry["source"])
    head = _parse(_LabsHead, labs, f"{file} [labs]")
    for group in (head.panels, head.extras):
        for name, codes in group.items():
            unknown = set(codes) - set(by_loinc)
            if unknown:
                raise ConfigError(f"{file} [labs] {name} 用了分析物表里没有的 LOINC {sorted(unknown)}")
    unknown = set(head.occasional) - set(head.extras)
    if unknown or not all(0 <= v <= 1 for v in head.occasional.values()):
        raise ConfigError(f"{file} [labs].occasional 须是 extras 里的组名 → [0, 1] 的概率")
    return SynthLabsConfig(
        inpatient_every_days=head.inpatient_every_days,
        inpatient_max_draws=head.inpatient_max_draws,
        ed_share=_share(head.ed_share, f"{file} [labs].ed_share"), ed_hours=head.ed_hours,
        outpatient_draw_share=_share(head.outpatient_draw_share,
                                     f"{file} [labs].outpatient_draw_share"),
        panels=head.panels, extras=head.extras, occasional=head.occasional, analytes=by_loinc,
        reference=reference,
        sources=dict(sources),
    )


@cache
def load_synth_config(config_dir: Path = CONFIG_DIR) -> SynthConfig:
    file = "synth.toml"
    raw = _load_toml(config_dir / file)
    sections = {"cohort", "knobs", "knob_levels", "knob_mimic", "bounds", "catalog", "facts",
                "change_evidence", "record_noise", "labs", "outpatient", "record", "note_absence",
                "orders", "llm", "budget", "qc", "quality"}
    if set(raw) != sections:
        raise ConfigError(f"{file} 的段应为 {sorted(sections)}，收到 {sorted(raw)}")
    mimic = _section(raw, "knob_mimic", {"K10_visible_share", "copy_share", "K15_snapshot_share",
                                         "K15_outside_share", "K16_correction_share",
                                         "K17_interchange_share"}, file)
    knobs = resolve_knobs(raw["knobs"], raw["knob_levels"], mimic)
    facts = _parse(FactsConfig, raw["facts"], f"{file} [facts]")
    for name, action in facts.actions.items():
        if action.kind not in CHANGE_KINDS:
            raise ConfigError(f"{file} [facts.actions].{name}.kind 须是 {CHANGE_KINDS} 之一")
    if len({r.code for r in facts.reasons}) != len(facts.reasons):
        raise ConfigError(f"{file} [[facts.reasons]] 的编码重复")
    for code in facts.secondary_codes:
        if code.effect is not None and code.effect not in facts.effects:
            raise ConfigError(f"{file} 背景编码 {code.code} 的 effect {code.effect!r} 未定义")
        if code.lab is not None and LAB_CONDITION.fullmatch(code.lab) is None:
            raise ConfigError(f"{file} 背景编码 {code.code} 的 lab 须写成 LOINC<值 / LOINC>值")
    if not 0 < facts.new_start_fraction <= 1 or not 0 < facts.course_days[0] <= facts.course_days[1]:
        raise ConfigError(f"{file} [facts]：new_start_fraction 在 (0, 1]，course_days 须 0 < 下 ≤ 上")
    for reason in facts.reasons:
        unknown = set(reason.actions) - set(facts.actions)
        if unknown or reason.effect not in facts.effects:
            raise ConfigError(f"{file} 住院原因 {reason.code} 的处置 {sorted(unknown)} 或效应 "
                              f"{reason.effect!r} 未定义")
    for cause in facts.causes:
        if cause.kind not in CHANGE_KINDS or cause.state not in CAUSE_STATES:
            raise ConfigError(f"{file} [[facts.causes]] {cause.reason!r}：kind / state 认不出")
        if (cause.state == "none") != (cause.evidence == "none"):
            raise ConfigError(f"{file} [[facts.causes]] {cause.reason!r}：state 与 evidence "
                              "须同为 none（只写原因）或同不为 none（带可见前因）")
        if ANY_DRUG in cause.targets and len(cause.targets) != 1:
            raise ConfigError(f"{file} [[facts.causes]] {cause.reason!r}：{ANY_DRUG!r} 须单独使用")
    for rule in facts.rules:
        if (rule.below is None) == (rule.above is None):
            raise ConfigError(f"{file} [[facts.rules]] {rule.reason!r} 须恰好给 below 或 above 之一")
    budget = _section(raw, "budget", {"hard_cap_usd", "stop_at_usd"}, file)
    hard_cap = _number(budget["hard_cap_usd"], f"{file} [budget].hard_cap_usd")
    stop_at = _number(budget["stop_at_usd"], f"{file} [budget].stop_at_usd")
    if not 0 < stop_at <= hard_cap:
        raise ConfigError(f"{file} [budget] 须 0 < stop_at_usd ≤ hard_cap_usd")
    qc = _section(raw, "qc", {"analyte_terms", "max_drugs_per_sentence"}, file)
    record = _parse(RecordConfig, raw["record"], f"{file} [record]")
    quality = _parse(QualityConfig, raw["quality"], f"{file} [quality]")
    review = quality.review
    if (set(review.anchors) != {str(n) for n in range(1, 6)} or not 1 <= review.min_score <= 5
            or not 1 <= review.floor_score <= review.min_score or review.recent_stays < 1
            or not 1 <= review.min_mean <= 5 or not review.dimensions):
        raise ConfigError(f"{file} [quality.review]：anchors 须恰好是 1–5，min_score / min_mean 在 1–5")
    if not 0 <= quality.min_bin_share <= 1 or quality.min_good > quality.target:
        raise ConfigError(f"{file} [quality]：min_bin_share 在 [0, 1]、min_good ≤ target")
    stages = [s.min_egfr for s in facts.ckd_stages]
    if not stages or stages != sorted(stages, reverse=True) or stages[-1] != 0:
        raise ConfigError(f"{file} [[facts.ckd_stages]] 须按 min_egfr 降序、最后一档为 0")
    if not set(facts.allergy_excludes) <= set(record.allergy_choices):
        raise ConfigError(f"{file} [facts.allergy_excludes] 的过敏原须是 [record].allergy_choices 之一")
    if not set(facts.sex_specific) <= {"F", "M"} or any(
            c.sex not in (None, "F", "M") for c in facts.surgical_history.choices):
        raise ConfigError(f"{file} 性别只认 F / M")
    if set(record.reason_documented) != set(CHANGE_RECORD_KINDS) or not all(
            0 <= p <= 1 for p in record.reason_documented.values()):
        raise ConfigError(f"{file} [record].reason_documented 须恰好给 {CHANGE_RECORD_KINDS} "
                          "各一个 [0, 1] 的概率")
    evidence = _parse(ChangeEvidenceConfig, raw["change_evidence"], f"{file} [change_evidence]")
    _check_change_evidence(evidence, f"{file} [change_evidence]")
    llm = _parse(SynthLlmConfig, raw["llm"], f"{file} [llm]")
    families = {model.split("/", 1)[0] for model in llm.writers}
    if len(llm.writers) != len(set(llm.writers)) or len(families) < 2 or not set(
            llm.writer_reasoning) <= set(llm.writers) or not set(
            llm.writer_reasoning.values()) <= REASONING_EFFORTS:
        raise ConfigError(f"{file} [llm]：writers 须是 ≥ 2 个不同家族（OpenRouter 前缀）的模型、不重复；"
                          f"writer_reasoning 的键须是写作模型、值须是 {sorted(REASONING_EFFORTS)} 之一")
    return SynthConfig(
        cohort=_parse(SynthCohortConfig, raw["cohort"], f"{file} [cohort]"),
        knobs=knobs, knob_table=raw["knob_levels"], knob_mimic=dict(mimic),
        bounds=_parse(SynthBounds, raw["bounds"], f"{file} [bounds]"),
        catalog=_parse(CatalogConfig, raw["catalog"], f"{file} [catalog]"),
        facts=facts, change_evidence=evidence,
        record_noise=_record_noise(raw["record_noise"], f"{file} [record_noise]"),
        labs=_synth_labs(raw["labs"], file),
        outpatient=_parse(OutpatientConfig, raw["outpatient"], f"{file} [outpatient]"),
        record=record,
        note_absence=_parse(NoteAbsenceConfig, raw["note_absence"], f"{file} [note_absence]"),
        orders=_parse(OrdersConfig, raw["orders"], f"{file} [orders]"),
        llm=llm,
        hard_cap_usd=hard_cap, stop_at_usd=stop_at,
        qc_analyte_terms=_parse(tuple[str, ...], qc["analyte_terms"], f"{file} [qc]"),
        qc_max_drugs_per_sentence=_positive_int(qc["max_drugs_per_sentence"],
                                                f"{file} [qc].max_drugs_per_sentence"),
        quality=quality,
    )


@dataclass(frozen=True)
class DoseForm:
    """成人常用剂量表的一种写法（剂型）。

    `scd` = "<RxNorm SCD 的成分名（含盐型）>|<剂型>"（有释放时长前缀的写成 "24 hr <成分名>|<剂型>"）：
    规格须是这组 SCD 的真实规格或其整数倍 / 半片（目录构造时核对），写法名默认由 SCD 名推出；
    不给 `scd` 的（浓度型、吸入剂、贴剂、滴眼液……每次剂量不是 SCD 规格）须给 `name` 与 `form`。"""

    unit: str
    #: 每次剂量（升序，书写形式）；空 = 不写剂量
    strengths: tuple[str, ...]
    #: 合法用法（[frequencies] 里的键），首次开药时在满足 max_daily 的里面均匀取
    frequencies: tuple[str, ...]
    route: str
    scd: str | None = None
    name: str | None = None
    form: str | None = None
    #: 剂量之后、途径之前的给药量（"2 puffs"、"1 drop"……）
    amount: str | None = None
    #: 每日最大量（与 strengths 同单位；复方按第一成分）。None = 说明书没有可用的上限
    max_daily: float | None = None
    #: 同一成分几种写法之间的相对权重
    weight: float = 1.0


@dataclass(frozen=True)
class DosingEntry:
    ingredient: str
    #: [sources] 的键
    source: str
    #: 具体出处（DailyMed setid / 公开资料标题）
    ref: str
    forms: tuple[DoseForm, ...]
    #: 复方的第二成分（同 [catalog].combinations 的 second）
    second: str | None = None


@dataclass(frozen=True)
class FormRoute:
    #: 剂型文字里的关键词（小写）
    match: str
    routes: tuple[str, ...]


@dataclass(frozen=True)
class DosingConfig:
    """成人常用剂量与频次表（configs/synth_dosing.toml）。"""

    sources: dict[str, str]
    #: 用法缩写 → 每日次数（按需用药按最多次数计）
    frequencies: dict[str, float]
    form_routes: tuple[FormRoute, ...]
    #: 表外药：用法、规格阶梯只留最常见规格的 [1/band, band] 倍
    fallback_frequencies: tuple[str, ...]
    fallback_band: float
    #: 表外药只取这些途径的写法（剂型推出的第一个途径）
    fallback_routes: tuple[str, ...]
    #: 表外药的用法：说明书用法一节里的措辞（用法键 → 正则），取最先出现的
    fallback_label_phrases: dict[str, str]
    drugs: tuple[DosingEntry, ...]

    def routes_for(self, form: str) -> tuple[str, ...]:
        """剂型 → 允许的给药途径（按 form_routes 顺序取第一个命中的）。认不出的剂型报错。"""
        text = form.lower()
        for rule in self.form_routes:
            if rule.match in text:
                return rule.routes
        raise ConfigError(f"剂型 {form!r} 不在 [[form_routes]] 里：无法判断给药途径")


def strength_value(strength: str) -> float:
    """"5-325" → 5.0（复方按第一成分）。"""
    return float(strength.split("-")[0])


@cache
def load_synth_dosing(config_dir: Path = CONFIG_DIR) -> DosingConfig:
    file = "synth_dosing.toml"
    raw = _load_toml(config_dir / file)
    cfg = _parse(DosingConfig, {
        "sources": raw.get("sources"), "frequencies": raw.get("frequencies"),
        "form_routes": raw.get("form_routes"),
        "fallback_frequencies": (raw.get("fallback") or {}).get("frequencies"),
        "fallback_band": (raw.get("fallback") or {}).get("band"),
        "fallback_routes": (raw.get("fallback") or {}).get("routes"),
        "fallback_label_phrases": (raw.get("fallback") or {}).get("label_phrases"),
        "drugs": raw.get("drug"),
    }, file)
    if set(raw) != {"sources", "frequencies", "form_routes", "fallback", "drug"} or set(
            raw["fallback"]) != {"frequencies", "band", "routes", "label_phrases"}:
        raise ConfigError(f"{file} 的段应为 sources / frequencies / form_routes / fallback / drug")
    if any(v <= 0 for v in cfg.frequencies.values()):
        raise ConfigError(f"{file} [frequencies] 的每日次数须为正")
    if (not set(cfg.fallback_frequencies) | set(cfg.fallback_label_phrases) <= set(cfg.frequencies)
            or cfg.fallback_band < 1):
        raise ConfigError(f"{file} [fallback] 的用法须在 [frequencies] 里、band ≥ 1")
    for key, pattern in cfg.fallback_label_phrases.items():
        try:
            re.compile(pattern)
        except re.error as exc:
            raise ConfigError(f"{file} [fallback].label_phrases.{key} 不是合法正则：{exc}") from exc
    seen: set[tuple[str, str | None]] = set()
    for entry in cfg.drugs:
        where = f"{file} [[drug]] {entry.ingredient}" + (f"+{entry.second}" if entry.second else "")
        key = (entry.ingredient.lower(), entry.second.lower() if entry.second else None)
        if key in seen:
            raise ConfigError(f"{where} 重复")
        seen.add(key)
        if entry.source not in cfg.sources or not entry.forms:
            raise ConfigError(f"{where}：出处须是 [sources] 的键，且至少一种写法")
        for form in entry.forms:
            if form.scd is None and (form.name is None or form.form is None):
                raise ConfigError(f"{where}：没有 scd 的写法须给 name 与 form")
            if form.scd is not None and form.form is not None:
                raise ConfigError(f"{where}：有 scd 的写法剂型取自 SCD，不另给 form")
            if not form.frequencies or not set(form.frequencies) <= set(cfg.frequencies):
                raise ConfigError(f"{where}：用法 {form.frequencies} 须是 [frequencies] 的键")
            dose_form = form.form if form.form is not None else form.scd.split("|", 1)[1]
            if form.route not in cfg.routes_for(dose_form):
                raise ConfigError(f"{where}：途径 {form.route} 与剂型 {dose_form!r} 不一致")
            values = [tuple(float(x) for x in s.split("-")) for s in form.strengths]
            if values != sorted(values) or len(set(values)) != len(values):
                raise ConfigError(f"{where}：规格须严格升序")
            if form.max_daily is not None:
                for s in form.strengths:
                    if not any(strength_value(s) * cfg.frequencies[f] <= form.max_daily + 1e-9
                               for f in form.frequencies):
                        raise ConfigError(f"{where}：规格 {s} 没有任何用法在每日上限 "
                                          f"{form.max_daily} 以内")
    return cfg


@dataclass(frozen=True)
class SynthCalibration:
    """校准出来的事实层 / 记录层参数（`scripts/synth_calibrate.py` 写 configs/synth_calibration.json）。

    每一项都是"让同口径测量对齐画像"的结果，不是对真实世界的测量；对齐的目标维度见脚本说明。"""

    meta: dict[str, str | int | float]
    #: 出院带药均衡长度的倍数，按慢病种数分层（键同画像 discharge_items_by_chronic_count；对齐各层的
    #: 长度分布。只用一个整体倍数时，0 种慢病的清单偏长、多种慢病的偏短）
    list_scale: dict[str, float]
    #: 选药权重的逐药倍数（对齐 medication.ingredient_frequency）；没列出的为 1
    drug_weight: dict[str, float]
    #: 慢病 × 药理大类的选药倍数（对齐 medication.class_given_chronic）
    chronic_boost: dict[str, dict[str, float]]
    #: 画像前 200 名之外的药按大类的选药倍数（对齐 medication.class_prevalence）；"_none" = 无类
    pool_class: dict[str, float]
    #: 门诊新开时按大类的选药倍数（对齐 medication.new_rate.by_class）；"_none" = 不属于任何类
    out_new_class: dict[str, float]
    #: 同一大类已在列时再选同类的接受概率（对齐 medication.same_class_by_group）
    dup_accept: dict[str, float]
    #: 停药 / 换剂量的对数几率偏移：按大类（"_none" = 不属于任何类）与按间隔分层
    stop_class: dict[str, float]
    stop_interval: dict[str, float]
    dose_class: dict[str, float]
    dose_interval: dict[str, float]
    #: 门诊新开（占本次入院清单的比例）：按间隔分层的基础率，按上次出院清单条目数分层的对数几率偏移
    new_base: dict[str, float]
    new_length: dict[str, float]
    #: 住院中：每条入院用药停用的概率、新开的基础率与缺口补足系数
    in_drop: float
    in_new_base: float
    in_new_deficit: float
    #: 同一间隔里同类联动变化的概率（K5 的 mimic 档）
    linked_share: float
    #: 住院间门诊调药：整段间隔门诊没调药的概率（对齐 complexity.changes_per_interval 的 0 处一格），
    #: 其余间隔的活跃度 Gamma 的形状（越小越离散；对齐有变化的间隔里只变 1 处的占比）
    quiet_share: float
    activity_shape: float
    #: 记录层："这位病人这种药"习惯用认不出写法的概率（有认不出写法的药才适用）、换写法概率、
    #: 习惯用商品名的概率、复方占比倍数
    abbrev_share: float
    #: 病人之间"爱用认不出写法"的离散度：病人级倍数 ~ Gamma(形状, 1/形状)，均值 1，形状越小越集中在
    #: 少数病人身上（对齐两侧全认出的住院对的清单长度：真实的认不出条目扎堆，长清单也常常全认出）
    abbrev_spread: float
    variant_switch: float
    brand_habit: float
    combo_scale: float
    #: 住院医嘱：入院用药住院期间不下医嘱（暂停）的概率、有 ≥2 行时换剂量的概率、
    #: 医嘱里住院专用药个数的倍数（行数与成分数按画像同分位耦合抽，不另设参数）
    held_share: float
    order_dose_adjust: float
    order_extra_scale: float
    #: 住院医嘱在出院前一天以前就停掉的概率（对齐 complexity.orders_stopped_early）
    order_early_stop: float
    #: 小结覆盖率 Beta(a, b)
    coverage_a: float
    coverage_b: float
    #: 每次住院的诊断条数随住院总次数增长的系数
    dx_growth: float
    #: 门诊抽血概率的倍数（对齐 lab.outpatient）
    outpatient_draw_scale: float
    #: 叙述段长度的倍数（对齐 note.chars）
    narrative_scale: float


@cache
def load_synth_calibration(config_dir: Path = CONFIG_DIR) -> SynthCalibration:
    path = config_dir / "synth_calibration.json"
    if not path.is_file():
        raise ConfigError(f"校准文件不存在：{path}（先跑 scripts/synth_calibrate.py --init）")
    return _parse(SynthCalibration, json.loads(path.read_text(encoding="utf-8")),
                  "synth_calibration.json")


# --------------------------------------------------------------------------------------
# 真实数据画像与合成版保真度（`synth/profile.py`、`synth/fidelity.py`，configs/profile.toml）
# --------------------------------------------------------------------------------------

#: 保真度的维度分组（`synth.profile.METRICS` 的 group 取值，与 [fidelity.group_weights] 一一对应）
PROFILE_GROUPS: Final = frozenset({"cohort", "medication", "note", "lab", "evidence", "between",
                                   "complexity"})


@dataclass(frozen=True)
class ProfileConfig:
    min_cell: int
    min_heading_notes: int
    min_stays: int
    #: 百分位（0–100），严格递增
    percents: tuple[float, ...]
    k_edges: tuple[int, ...]
    interval_edges: tuple[int, ...]
    list_length_edges: tuple[int, ...]
    note_delay_hours: tuple[int, ...]
    top_ingredients: int
    top_icd_categories: int
    top_lab_items: int
    #: 住院医嘱停在出院前这么多小时之前，算"住院中途停用"
    early_stop_hours: int
    #: 病名 → {"icd10": 前缀, "icd9": 前缀}
    chronic_icd: dict[str, dict[str, tuple[str, ...]]]
    #: 病名 → SNOMED CT 编码（合成版）
    chronic_snomed: dict[str, tuple[str, ...]]
    #: 药理大类 → ATC 前缀
    med_classes: dict[str, tuple[str, ...]]
    aligned_distance: float
    small_sample: int
    group_weights: dict[str, float]


def _edges(value: object, where: str) -> tuple[int, ...]:
    items = tuple(_int(v, where) for v in _list(value, where))
    if not items or items[0] < 0 or any(b <= a for a, b in zip(items, items[1:], strict=False)):
        raise ConfigError(f"{where} 必须是非空、非负、严格递增的整数列表，收到 {value!r}")
    return items


def _strings(value: object, where: str) -> tuple[str, ...]:
    items = tuple(_string(v, where) for v in _list(value, where))
    if not items:
        raise ConfigError(f"{where} 不能为空")
    return items


@cache
def load_profile_config(config_dir: Path = CONFIG_DIR) -> ProfileConfig:
    file = "profile.toml"
    raw = _load_toml(config_dir / file)
    sections = {"privacy", "cohort", "quantiles", "strata", "top", "chronic", "med_classes",
                "complexity", "fidelity"}
    if set(raw) != sections:
        raise ConfigError(f"{file} 的段应为 {sorted(sections)}，收到 {sorted(raw)}")
    privacy = _section(raw, "privacy", {"min_cell", "min_heading_notes"}, file)
    cohort = _section(raw, "cohort", {"min_stays"}, file)
    quantiles = _section(raw, "quantiles", {"percents"}, file)
    strata = _section(raw, "strata", {"k", "interval_days", "list_length", "note_delay_hours"},
                      file)
    top = _section(raw, "top", {"ingredients", "icd_categories", "lab_items"}, file)
    chronic = _section(raw, "chronic", {"icd", "snomed"}, file)
    complexity = _section(raw, "complexity", {"early_stop_hours"}, file)
    fidelity = _section(raw, "fidelity", {"aligned_distance", "small_sample", "group_weights"},
                        file)

    where = f"{file} [quantiles].percents"
    percents = tuple(_number(v, where) for v in _list(quantiles["percents"], where))
    if not percents or any(not 0 < p < 100 for p in percents) or any(
        b <= a for a, b in zip(percents, percents[1:], strict=False)
    ):
        raise ConfigError(f"{where} 必须是 (0, 100) 内严格递增的数")
    min_stays = _positive_int(cohort["min_stays"], f"{file} [cohort].min_stays")
    if min_stays < 2:
        raise ConfigError(f"{file} [cohort].min_stays 不能小于 2（评测单元要求 k ≥ 2）")
    k_edges = _edges(strata["k"], f"{file} [strata].k")
    if k_edges[0] != 2:
        raise ConfigError(f"{file} [strata].k 必须从 2 开始（评测单元 k ≥ 2）")
    interval_edges = _edges(strata["interval_days"], f"{file} [strata].interval_days")
    if interval_edges[0] != 0:
        raise ConfigError(f"{file} [strata].interval_days 必须从 0 开始")
    length_edges = _edges(strata["list_length"], f"{file} [strata].list_length")
    if length_edges[0] != 1:
        raise ConfigError(f"{file} [strata].list_length 必须从 1 开始（至少一条编号条目才分层）")
    delay = _edges(strata["note_delay_hours"], f"{file} [strata].note_delay_hours")

    icd, snomed = chronic["icd"], chronic["snomed"]
    if not isinstance(icd, dict) or not isinstance(snomed, dict) or set(icd) != set(snomed):
        raise ConfigError(f"{file} [chronic.icd] 与 [chronic.snomed] 的病名必须一一对应")
    chronic_icd: dict[str, dict[str, tuple[str, ...]]] = {}
    for name, rule in icd.items():
        if not isinstance(rule, dict) or set(rule) != {"icd10", "icd9"}:
            raise ConfigError(f"{file} [chronic.icd].{name} 必须恰好有 icd10 / icd9 两个键")
        chronic_icd[name] = {v: _strings(rule[v], f"{file} [chronic.icd].{name}.{v}")
                             for v in ("icd10", "icd9")}
    chronic_snomed = {name: _strings(codes, f"{file} [chronic.snomed].{name}")
                      for name, codes in snomed.items()}

    classes = raw["med_classes"]
    if not isinstance(classes, dict) or not classes:
        raise ConfigError(f"{file} [med_classes] 不能为空")
    med_classes = {name: _strings(prefixes, f"{file} [med_classes].{name}")
                   for name, prefixes in classes.items()}

    weights = fidelity["group_weights"]
    if not isinstance(weights, dict) or set(weights) != PROFILE_GROUPS:
        raise ConfigError(f"{file} [fidelity.group_weights] 的组应为 {sorted(PROFILE_GROUPS)}")
    group_weights = {g: _number(w, f"{file} [fidelity.group_weights].{g}")
                     for g, w in weights.items()}
    if any(w < 0 for w in group_weights.values()) or not any(group_weights.values()):
        raise ConfigError(f"{file} [fidelity.group_weights] 必须非负且不全为 0")
    return ProfileConfig(
        min_cell=_positive_int(privacy["min_cell"], f"{file} [privacy].min_cell"),
        min_heading_notes=_positive_int(privacy["min_heading_notes"],
                                        f"{file} [privacy].min_heading_notes"),
        min_stays=min_stays,
        percents=percents,
        k_edges=k_edges,
        interval_edges=interval_edges,
        list_length_edges=length_edges,
        note_delay_hours=delay,
        top_ingredients=_positive_int(top["ingredients"], f"{file} [top].ingredients"),
        top_icd_categories=_positive_int(top["icd_categories"], f"{file} [top].icd_categories"),
        top_lab_items=_positive_int(top["lab_items"], f"{file} [top].lab_items"),
        early_stop_hours=_positive_int(complexity["early_stop_hours"],
                                       f"{file} [complexity].early_stop_hours"),
        chronic_icd=chronic_icd,
        chronic_snomed=chronic_snomed,
        med_classes=med_classes,
        aligned_distance=_share(fidelity["aligned_distance"],
                                f"{file} [fidelity].aligned_distance"),
        small_sample=_positive_int(fidelity["small_sample"], f"{file} [fidelity].small_sample"),
        group_weights=group_weights,
    )

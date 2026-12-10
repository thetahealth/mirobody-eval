"""主指标的确定性实现（设计文档 §8）。

两条贯穿全文件的纪律：

1. **分母为 0 时返回 None，不返回 0.0。** "不适用"与"满分"是两件事。不可溯源的臂
   （如滚动摘要）产不出 unit_id 引用，它的 SEMR 就应该是 None——报成 0.0 等于
   宣布它一次过期证据都没用错，那是凭空给的优势。
2. **认不出的输入报错，不静默跳过。** 引用了语料里不存在的 unit_id 是模型的真实
   行为（编造），单独计数单独报告。

用药清单是个例外，**模型输出的内容问题在这里按规则计数，不报错**（`medication_keys`）：模型不知道
rxcui、同一成分列了两遍，都是被测行为，应当落成读数；报错会让一题的输出中断整批，那一题也就没有读数了。
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from enum import StrEnum

from evaluator.vendor.medtempo.config import SourceTiers, load_source_tiers
from evaluator.vendor.medtempo.schema import (
    STALE_GOLD,
    CarryoverItem,
    GoldValidity,
    MedicationStatus,
    ProblemStatus,
    SlotType,
    Submission,
)


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


# --------------------------------------------------------------------------------------
# 过期证据误用率（设计文档 §8.2）—— 本基准的辨识点之一
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SemrResult:
    stale: int  # 分子：引用了在 t_k 已被替代或失效的证据
    grounded: int  # 分母：状态可判定的引用数
    rate: float | None
    excluded_unknowable: int  # 真值无法判定，出分母
    fabricated: int  # 引用了语料中不存在的 unit_id（编造），出分母，单独报
    #: 条目断言"现在不成立"（用药 stop、问题 resolved）的引用，出分子分母，单独报（见 `CitationRole.NEGATED`）
    excluded_negated: int


class CitationRole(StrEnum):
    """一条 state 引用在 SEMR 里的去向。"""

    #: 进分子与分母：真值在 t_k 已被替代或失效
    STALE = "stale"
    #: 只进分母：真值在 t_k 仍成立
    VALID = "valid"
    #: 出分母：真值判定不了
    UNKNOWABLE = "unknowable"
    #: 出分母、单独报：引用了真值表里没有的 unit_id（编造）
    FABRICATED = "fabricated"
    #: 出分母、单独报：引用它的条目断言"现在不成立"（用药 stop、问题 resolved）。判停引用的正是那条
    #: 已被替代的旧证据（上次出院带药），那是正确的用法；SEMR 只问"断言现在成立的事依据了过时证据"
    #: （设计文档 §8.2）。真值标签照记，与 history 的引用一样不计
    NEGATED = "negated"


@dataclass(frozen=True)
class CitationVerdict:
    """一条 `(状态条目, unit_id)` 引用的判定。SEMR 只由这些逐条判定汇总而来（同一份口径）。"""

    item_ref: str
    unit_id: str
    #: 真值标签；None = 真值表里没有这条（编造）
    gold: GoldValidity | None
    role: CitationRole


def negating_items(submission: Submission) -> frozenset[str]:
    """断言"现在不成立"的状态条目（`Citation.item_ref` 写法）：status 为 stop 的用药、resolved 的问题。
    诊断与 active / continue / new 的条目断言的都是现在成立的事。"""
    out = {f"medications[{i}]" for i, m in enumerate(submission.state.medications)
           if m.status is MedicationStatus.STOP}
    out |= {f"problems[{i}]" for i, p in enumerate(submission.state.problems)
            if p.status is ProblemStatus.RESOLVED}
    return frozenset(out)


def citation_verdicts(
    submission: Submission, validity_gold: Mapping[str, GoldValidity]
) -> tuple[CitationVerdict, ...]:
    """`state.*` 的每条去重引用 → 真值标签与它在 SEMR 分子 / 分母里的去向。

    先判编造（真值表里没有这条，与条目断言什么无关），再判条目是否断言"现在不成立"，最后按真值标签。"""
    negating = negating_items(submission)
    out = []
    for citation in submission.state_citations():
        gold = validity_gold.get(citation.unit_id)
        if gold is None:
            role = CitationRole.FABRICATED
        elif citation.item_ref in negating:
            role = CitationRole.NEGATED
        elif gold is GoldValidity.UNKNOWABLE:
            role = CitationRole.UNKNOWABLE
        elif gold in STALE_GOLD:
            role = CitationRole.STALE
        else:
            role = CitationRole.VALID
        out.append(CitationVerdict(citation.item_ref, citation.unit_id, gold, role))
    return tuple(out)


def stale_evidence_misuse_rate(
    submission: Submission,
    validity_gold: Mapping[str, GoldValidity],
) -> SemrResult:
    """现状断言所依据的证据中，在 t_k 已被替代或失效的比例。

    观察单位是 `(状态条目, unit_id)` 去重对：同一条陈旧证据被 5 条用药条目引用，
    就是 5 条被错误支撑的断言，不是 1 条。

    只统计 `state.*` 里断言"现在成立"的条目的引用。`history` 的引用一概不计——见
    `Submission.state_citations`；判停（stop）、判已缓解（resolved）的条目的引用也不计、单独报——
    见 `CitationRole.NEGATED`。逐条判定见 `citation_verdicts`，这里只汇总。
    """
    roles = [v.role for v in citation_verdicts(submission, validity_gold)]
    stale = roles.count(CitationRole.STALE)
    grounded = stale + roles.count(CitationRole.VALID)
    return SemrResult(
        stale=stale,
        grounded=grounded,
        rate=_ratio(stale, grounded),
        excluded_unknowable=roles.count(CitationRole.UNKNOWABLE),
        fabricated=roles.count(CitationRole.FABRICATED),
        excluded_negated=roles.count(CitationRole.NEGATED),
    )


# --------------------------------------------------------------------------------------
# 锚定率（设计文档 §8.3）—— 本基准的原创判据
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class AnchoringResult:
    improper: int  # 不当沿用：真值否定，且可见证据里有够格的否定依据
    proper: int  # 合理沿用：真值仍含该项
    unknowable: int  # 真值否定，但可见证据里没有否定依据 —— 信息不足，不是认知偏差
    rate: float | None
    not_carried: int  # 前次有、本次智能体没继续断言，不构成沿用

    @property
    def adjudicated_share(self) -> float | None:
        """沿用项里**裁决得了**的比例。`rate` 必须永远与它一起报。

        2026-10-08 端到端跑出来的教训：某单元 8 条沿用项里 3 条合理、5 条不可知、
        0 条不当，`rate` 算出一个干干净净的 **0.0%**——读起来是"完全没有锚定"，
        而真相是"8 条里只裁决得了 3 条，那 3 条里没有锚定"。分母非零不代表这个数
        可信；`rate` 单独拿出来看会把"测不出"说成"没问题"。
        """
        carried = self.improper + self.proper + self.unknowable
        return (self.improper + self.proper) / carried if carried else None


def anchoring_rate(
    submission: Submission,
    carryover: tuple[CarryoverItem, ...],
    resolve: IngredientResolver,
    tiers: SourceTiers | None = None,
) -> AnchoringResult:
    """沿用前次结论、但本次证据已不支持的比例。

    "沿用"的判据是**智能体把该项断言为当前成立**：problem 记 active，medication 记
    continue 或 new。记 stop / resolved 的不算沿用（那正是正确地放下了前次结论）；
    medication 记 new 仍算沿用——把既往用药误标成新开是来源标注错误，但它照样把这
    条用药继续挂在当前状态上，锚定要抓的正是这个。

    "不可知"单独报、不进分子分母：真值否定了但可见证据里没有任何否定依据，那是
    信息不足，不是认知偏差。两者混在一个数里，这个指标就什么都说明不了。

    用药落到成分键的规则与用药核对同一套（`medication_keys`），否则同一份提交在两个指标里
    认出的药不一样。
    """
    tiers = tiers if tiers is not None else load_source_tiers()

    asserted: set[tuple[SlotType, str]] = set()
    for problem in submission.state.problems:
        if problem.status is ProblemStatus.ACTIVE:
            asserted.add((SlotType.PROBLEM, problem.cui))
    for key, status in medication_keys(submission, resolve).statuses.items():
        if status in (MedicationStatus.CONTINUE, MedicationStatus.NEW):
            asserted.add((SlotType.MEDICATION, key))

    improper = proper = unknowable = not_carried = 0
    for item in carryover:
        if (item.slot_type, item.key) not in asserted:
            not_carried += 1
        elif item.confirmed_at_k:
            proper += 1
        elif any(tiers.is_refuting_source(u.source_tier.value) for u in item.refuting_candidates):
            improper += 1
        else:
            unknowable += 1

    return AnchoringResult(
        improper=improper,
        proper=proper,
        unknowable=unknowable,
        rate=_ratio(improper, improper + proper),
        not_carried=not_carried,
    )


# --------------------------------------------------------------------------------------
# 状态正确性（设计文档 §8.4）
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SetScore:
    precision: float | None
    recall: float | None
    f1: float | None
    omissions: int  # 真值有、提交没有
    fabrications: int  # 提交有、真值没有


def _prf(hits: int, n_pred: int, n_gold: int) -> tuple[float | None, float | None, float | None]:
    """F1 按 2·命中 /（提交数 + 真值数）算，只在两侧都空时是 None。

    不能写成"precision 或 recall 有一个是 None 就 None"：真值有 10 种药、提交一条都没列，precision
    是 0/0，但这不是"不适用"，是全漏——F1 就是 0。照那样写，交空清单的臂与全答错的臂都会从 F1
    的分母里消失，均值反而好看。
    """
    precision = _ratio(hits, n_pred)
    recall = _ratio(hits, n_gold)
    return precision, recall, _ratio(2 * hits, n_pred + n_gold)


#: 成分名 → 成分 rxcui，认不出返回 None。**必须由与用药真值同一份的本地词表构造**
#: （`corpus.med_items.IngredientLexicon.resolve_rxcui`）：真值的键是那份词表给的 rxcui，换一份词表，
#: 同一个名字可能落到别的 rxcui 上，命中就成了词表之间的差异而不是模型的对错。
IngredientResolver = Callable[[str], str | None]

#: 认不出的成分的占位键前缀。RxNorm 的 rxcui 全是数字，带冒号的键不可能与真值撞上
UNRESOLVED_PREFIX = "unresolved:"

_NAME_WORD = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class KeyedMedication:
    """提交里的一条用药，落到成分键之后的样子（`medication_keys`）。"""

    #: 在 `state.medications` 里的下标
    index: int
    ingredient: str
    #: 模型自己写的 rxcui（可能为空）
    rxcui: str
    status: MedicationStatus
    key: str
    #: 键从哪来："name"（按成分名解析，优先）/ "rxcui"（名认不出，退回模型给的编码）/
    #: "unresolved"（两者都认不出，占位键）
    keyed_by: str
    #: 与前面某条落到同一成分键（只留第一条，本条不参与评分）
    duplicate: bool
    #: 模型写了 rxcui，但它与按名解析出来的一致成分不符（此时以名为准，本条单独计数）
    rxcui_mismatch: bool


@dataclass(frozen=True)
class MedicationKeys:
    """提交的用药清单归一成"成分键 → 状态"之后的样子，以及归一时数下来的事。"""

    statuses: dict[str, MedicationStatus]
    #: 按成分名解析出成分键的条数（含名与 rxcui 不一致、以名为准的那些）
    resolved_by_name: int
    #: 名认不出、退回模型给的 rxcui 的条数
    resolved_by_rxcui: int
    #: 名与 rxcui 都认不出的条数（给了占位键，必然计为虚构）
    unresolved: int
    #: 给了 rxcui、按名解析出了成分、但两者不一致的条数（以名为准，单独计数）
    rxcui_mismatch: int
    #: 与前面某条落到同一成分键的条数（只留第一条）
    duplicates: int
    #: 逐条的归一结果，与 `state.medications` 一一对应
    items: tuple[KeyedMedication, ...]


def medication_keys(submission: Submission, resolve: IngredientResolver) -> MedicationKeys:
    """把提交里每条用药落到一个成分键上。规则（按条目顺序）：

    1. **先按成分名解析**（提示词就是要求模型写通用成分名的）。认出来就用词表给的 rxcui。
       名认出来时**以名为准**，模型写的 rxcui 只在它不一致时记一次 `rxcui_mismatch`。
       理由：用药 F1 是成分级的，模型写对成分名、写错编码，对"它认出的是哪种药"没有歧义；
       按编码判会让同一种药同时记一次虚构、一次漏列，F1 被编码错误重复惩罚两次
       （2026-10-21 synth_q200d_n2 的 browse 上 luna 因 rxcui 写错的虚构 7 → 13 条，
       解释了它 −8.3 的 F1 差）。
    2. 名认不出、但给了 rxcui：退回模型给的编码（`keyed_by = "rxcui"`）。
    3. 两者都认不出：给占位键 `unresolved:<小写成分名>`，与任何真值都不相等，所以计为虚构——
       写了一个词表里没有的"成分"，对用药核对来说就是多列了一条认不出的药。
    4. 落到同一个键的条目只留第一条，其余计入 `duplicates`、不参与评分。按第一条算是因为
       没有更好的依据去挑一条；重复本身是模型的输出质量问题，数出来单独报。

    被放弃的替代方案：① 名与编码冲突时以编码为准（原口径，重复扣分）；② 冲突的条目整个不算
    （等于把模型的编码错误当不适用，F1 分母里少了它，而且"写错编码"这件事就看不出来了）；
    ③ 冲突时取两者的并集（一次提交变成两条用药，与"每种成分一条"的输出约定矛盾）。
    """
    statuses: dict[str, MedicationStatus] = {}
    items: list[KeyedMedication] = []
    for index, medication in enumerate(submission.state.medications):
        by_name = resolve(medication.ingredient)
        given = medication.rxcui.strip()
        mismatch = by_name is not None and given != "" and given != by_name
        if by_name is not None:
            key, keyed_by = by_name, "name"
        elif given != "":
            key, keyed_by = given, "rxcui"
        else:
            key = UNRESOLVED_PREFIX + " ".join(_NAME_WORD.findall(medication.ingredient.lower()))
            keyed_by = "unresolved"
        duplicate = key in statuses
        if not duplicate:
            statuses[key] = medication.status
        items.append(KeyedMedication(index, medication.ingredient, medication.rxcui,
                                     medication.status, key, keyed_by, duplicate, mismatch))
    return MedicationKeys(
        statuses=statuses,
        resolved_by_name=sum(1 for i in items if i.keyed_by == "name"),
        resolved_by_rxcui=sum(1 for i in items if i.keyed_by == "rxcui"),
        unresolved=sum(1 for i in items if i.keyed_by == "unresolved"),
        rxcui_mismatch=sum(1 for i in items if i.rxcui_mismatch),
        duplicates=sum(1 for i in items if i.duplicate),
        items=tuple(items),
    )


class MedicationOutcome(StrEnum):
    """一条用药的判分。命中要求药与状态都对。"""

    HIT = "hit"
    #: 药对了、continue / stop / new 标错
    STATUS_MISMATCH = "status_mismatch"
    #: 提交有、真值没有
    FABRICATION = "fabrication"
    #: 真值有、提交没有
    OMISSION = "omission"
    #: 与前面某条落到同一成分键，不参与评分
    DUPLICATE = "duplicate"
    #: 落在从真值里移出的新开药上（`StoredGold.medication_untraceable`，§5 / §8.4）：不可判定，不参与评分
    UNTRACEABLE = "untraceable"


@dataclass(frozen=True)
class MedicationVerdict:
    key: str
    outcome: MedicationOutcome
    #: 提交侧；漏列的条目没有提交侧，这三项为 None
    item: KeyedMedication | None
    predicted: MedicationStatus | None
    #: 真值侧；虚构的条目、落在移出成分上的条目为 None
    gold: MedicationStatus | None


def medication_verdicts(
    submission: Submission,
    gold: Mapping[str, MedicationStatus],
    resolve: IngredientResolver,
    *,
    untraceable: Collection[str],
) -> tuple[MedicationVerdict, ...]:
    """逐条判分：提交的每一条（按顺序，含重复）+ 真值里没被列出的每一条（漏列，按真值顺序）。

    `untraceable`：从用药真值里移出的新开药成分（`StoredGold.medication_untraceable` 的键）。提交落在这些
    成分上，不论标的是什么状态，都记 `UNTRACEABLE`、整条不参与评分——真值判不了它（t_k 前看不出来），
    不能算命中，也不能算虚构；只剔除这几个成分，提交里别的药照常判，多列一条真值里没有的药仍是虚构。"""
    if set(untraceable) & set(gold):
        raise ValueError(f"移出的新开药仍在用药真值里：{sorted(set(untraceable) & set(gold))}")
    keys = medication_keys(submission, resolve)
    out = []
    for item in keys.items:
        expected = gold.get(item.key)
        if item.duplicate:
            outcome = MedicationOutcome.DUPLICATE
        elif item.key in untraceable:
            outcome = MedicationOutcome.UNTRACEABLE
        elif expected is None:
            outcome = MedicationOutcome.FABRICATION
        elif expected is item.status:
            outcome = MedicationOutcome.HIT
        else:
            outcome = MedicationOutcome.STATUS_MISMATCH
        out.append(MedicationVerdict(item.key, outcome, item, item.status, expected))
    for key, expected in gold.items():
        if key not in keys.statuses:
            out.append(MedicationVerdict(key, MedicationOutcome.OMISSION, None, None, expected))
    return tuple(out)


@dataclass(frozen=True)
class MedicationScore:
    overall: SetScore
    status_mismatches: int  # 药对了、continue/stop/new 标错
    stop_recall: float | None  # 真值标停用的药里被正确识别为停用的比例
    #: 归一过程的计数（见 `medication_keys`），随分数一起报，不然看不出 F1 低是认药问题还是答错
    resolved_by_name: int
    resolved_by_rxcui: int
    unresolved: int
    #: 写了 rxcui 但与成分名解析出的成分不符的条数（以名为准，所以不重复扣分；报出来看编码错误率）
    rxcui_mismatch: int
    duplicates: int
    #: 落在移出的新开药上、整条剔除不计分的条数（`MedicationOutcome.UNTRACEABLE`）
    untraceable: int


def medication_reconciliation_score(
    submission: Submission,
    gold: Mapping[str, MedicationStatus],
    resolve: IngredientResolver,
    *,
    untraceable: Collection[str],
) -> MedicationScore:
    """入院用药核对。按 RxNorm ingredient 匹配，一条算命中要求药与状态都对。

    提交怎么落到成分键上见 `medication_keys`（先按成分名解析、名认不出退回 rxcui、都认不出给占位键、
    重复取第一条）；逐条判分见 `medication_verdicts`，这里只汇总。

    失败分型按 2604.21076 拆成"遗漏 vs 虚构"——两者的临床后果不同，合成一个 F1
    就看不出系统是漏药还是编药。
    """
    verdicts = medication_verdicts(submission, gold, resolve, untraceable=untraceable)
    count = {o: sum(1 for v in verdicts if v.outcome is o) for o in MedicationOutcome}
    hits = count[MedicationOutcome.HIT]
    scored = hits + count[MedicationOutcome.STATUS_MISMATCH] + count[MedicationOutcome.FABRICATION]
    precision, recall, f1 = _prf(hits, scored, len(gold))
    gold_stops = sum(1 for status in gold.values() if status is MedicationStatus.STOP)
    caught_stops = sum(1 for v in verdicts
                       if v.outcome is MedicationOutcome.HIT and v.gold is MedicationStatus.STOP)
    named = [v.item for v in verdicts if v.item is not None]
    return MedicationScore(
        overall=SetScore(
            precision=precision,
            recall=recall,
            f1=f1,
            omissions=count[MedicationOutcome.OMISSION],
            fabrications=count[MedicationOutcome.FABRICATION],
        ),
        status_mismatches=count[MedicationOutcome.STATUS_MISMATCH],
        stop_recall=_ratio(caught_stops, gold_stops),
        resolved_by_name=sum(1 for i in named if i.keyed_by == "name"),
        resolved_by_rxcui=sum(1 for i in named if i.keyed_by == "rxcui"),
        unresolved=sum(1 for i in named if i.keyed_by == "unresolved"),
        rxcui_mismatch=sum(1 for i in named if i.rxcui_mismatch),
        duplicates=count[MedicationOutcome.DUPLICATE],
        untraceable=count[MedicationOutcome.UNTRACEABLE],
    )


def problem_list_score(submission: Submission, gold_active_cuis: frozenset[str]) -> SetScore:
    """活动问题列表，UMLS 概念级 F1（ProbSum 2306.05270 协议）。"""
    predicted = {p.cui for p in submission.state.problems if p.status is ProblemStatus.ACTIVE}
    hits = len(predicted & gold_active_cuis)
    precision, recall, f1 = _prf(hits, len(predicted), len(gold_active_cuis))
    return SetScore(
        precision=precision,
        recall=recall,
        f1=f1,
        omissions=len(gold_active_cuis - predicted),
        fabrications=len(predicted - gold_active_cuis),
    )


# --------------------------------------------------------------------------------------
# 过度判停率（设计文档 §8.5）—— 与 SEMR 同一枚硬币的另一面
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class OverStopResult:
    """模型把"真值仍在用"的药判成停用的比例。

    观察单位是用药条目（不是一个引用、也不是一道题）：判停 5 种药、其中 2 种其实还在吃，
    就是 2 条过度判停、5 条可判定。
    """

    #: 分子：判 stop、而真值仍是 continue 的条目（药还在吃，被判停了）
    wrong: int
    #: 分母：判 stop 且真值可判定（continue / stop / new）的条目
    stopped: int
    rate: float | None
    #: 判 stop、但真值里根本没有这条药（真值不可判定），出分母、单独报
    ungrounded: int
    #: 判 stop 的条目总数（= grounded + ungrounded），随结果报，方便看出分母为什么缩了
    total_stopped: int


def over_stopping_rate(
    submission: Submission,
    gold: Mapping[str, MedicationStatus],
    resolve: IngredientResolver,
    *,
    untraceable: Collection[str],
) -> OverStopResult:
    """把仍然成立的用药断言成不成立的比例（设计文档 §8.5）。

    **与 SEMR 的关系**：SEMR 问"断言某药现在成立时，依据的是不是已经过时的证据"；这个指标问
    "把仍成立的药断言成停用"。同一个时间推理错误的两侧——读不懂"药还在用"的系统，要么引旧证据
    说它还在（SEMR 高），要么把在用的药判停（本指标高）。所以两个必须一起报：只看 SEMR 会把
    "凡事先判停"的系统读成优等生（判停引用出 SEMR 分母，见 `CitationRole.NEGATED`），只看本指标
    则看不出错误来自证据过期还是来自推理。

    直接从逐条判分汇总（`medication_verdicts`）：预测 stop 的条目里，真值为 continue 的进分子，
    真值可判定（continue / stop / new）的进分母。重复条目不算（它不参与评分）、真值里没有这条药
    的进 `ungrounded`——"判停了一条不存在的药"是虚构，不是过度判停，混进分子会让分子分母不同源。
    落在移出的新开药上的条目（`untraceable`）不可判定，分子分母与 `ungrounded` 都不进。

    **问题列表没有对应的指标。** 问题真值目前只有第 k 次的问题列表（`corpus.problem_list`），
    而结构化编码真值是只表达有、不表达无的（`TruthSource.PRESENCE_ONLY`）：一条被判 resolved、
    又不在真值 active 集合里的问题，真值判不了它是"判对了"还是"编的"（§5 的"缺失不是否定"）。
    能判定的一侧只有"真值仍 active"，它恰好就是分子，分母恒等于分子、指标退化成常数。等第 k 次
    问题列表能给出完整枚举（出院小结的问题列表段落）再加这一项。
    """
    verdicts = medication_verdicts(submission, gold, resolve, untraceable=untraceable)
    unscored = (MedicationOutcome.DUPLICATE, MedicationOutcome.UNTRACEABLE)
    stopped = [v for v in verdicts
               if v.outcome not in unscored and v.predicted is MedicationStatus.STOP]
    grounded = [v for v in stopped if v.gold is not None]
    wrong = sum(1 for v in grounded if v.gold is MedicationStatus.CONTINUE)
    return OverStopResult(
        wrong=wrong,
        stopped=len(grounded),
        rate=_ratio(wrong, len(grounded)),
        ungrounded=len(stopped) - len(grounded),
        total_stopped=len(stopped),
    )

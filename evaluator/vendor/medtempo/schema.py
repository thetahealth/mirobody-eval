"""基准的核心数据类型：证据单元、召回证据、真值标签、智能体提交。

提交侧解析是**严格**的：认不出的字段、缺失的字段、非法枚举值一律报错，不静默跳过、
不回退默认值。评分口径成立的前提是输入结构确定——一个被悄悄忽略的字段就是一个
说不清的分数。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum, StrEnum
from typing import Any, TypeVar


class SchemaError(ValueError):
    """提交或语料不符合 schema。"""


class SourceTier(StrEnum):
    """证据来源。等级（数字）在 configs/source_tier.toml，不在这里。"""

    LAB = "lab"
    ORDER = "order"
    PHYSICIAN_NOTE = "physician_note"
    DISCHARGE_SUMMARY = "discharge_summary"
    PATIENT_REPORT = "patient_report"


class TimeSource(StrEnum):
    """双时间戳的来源等级（设计文档 §4.1）。基准要报告各级占比。"""

    NATIVE = "native"  # 结构化表天然双时间（采样时刻 / 结果录入时刻）
    INFERRED = "inferred"  # 记录时间按规则推定（如 ICD 编码记为该次出院时刻）
    EXTRACTED = "extracted"  # 文本抽取，事件时间不可靠


class ValidityStatus(StrEnum):
    """**记忆系统侧**的事实状态，由参赛系统产出。不参与评分，只用于内在指标对照。"""

    VALID = "valid"
    SUPERSEDED = "superseded"
    PENDING_VERIFICATION = "pending_verification"
    EXPIRED = "expired"


class GoldValidity(StrEnum):
    """**评分侧**的有效状态真值，由后验规则引擎产出（设计文档 §5）。

    与 ValidityStatus 分开定义是刻意的，不是重复：真值层没有 pending_verification
    （后验视角下不存在"待核实"，第 k 次记录要么确认要么否定要么沉默），
    记忆层没有 unknowable（那是真值的缺失，不是系统的状态）。把两者合成一个枚举，
    就等于允许用系统自己的状态去填真值——那正是 §5 要防的循环论证。
    """

    VALID = "valid"
    SUPERSEDED = "superseded"
    EXPIRED = "expired"
    UNKNOWABLE = "unknowable"


#: 计入过期证据误用的真值状态。
STALE_GOLD: frozenset[GoldValidity] = frozenset({GoldValidity.SUPERSEDED, GoldValidity.EXPIRED})


class SlotType(StrEnum):
    """槽位类型：同一槽位内的事实才互相比较、互相替代。"""

    PROBLEM = "problem"
    MEDICATION = "medication"
    LAB_VALUE = "lab_value"
    ALLERGY = "allergy"
    PROCEDURE = "procedure"


class ProblemStatus(StrEnum):
    ACTIVE = "active"
    RESOLVED = "resolved"


class MedicationStatus(StrEnum):
    CONTINUE = "continue"
    STOP = "stop"
    NEW = "new"


class UntraceableReason(StrEnum):
    """真值里的新开药为什么被移出用药真值、记为不可判定（设计文档 §5、§8.4，`corpus.traceability`）：
    上次出院之后、t_k 之前的可见证据里没有这种成分。按它在可见证据里别处出现过没有分两种。"""

    #: 全部可见证据里都没有这种成分
    NEVER_VISIBLE = "never_visible"
    #: 只出现在上次出院及更早的证据里（例如更早住院用过、停了，这次又在用）
    BEFORE_PRIOR_DISCHARGE = "before_prior_discharge"


# --------------------------------------------------------------------------------------
# 语料侧
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class EvidenceUnit:
    """证据单元：所有记忆系统的共享入口（设计文档 §3.1）。"""

    unit_id: str
    admission_id: str
    text: str
    event_time: datetime
    record_time: datetime
    time_source: TimeSource
    source_tier: SourceTier
    concept: str | None = None


@dataclass(frozen=True)
class Evidence:
    """`Memory.recall` 返回的一条证据。

    `unit_id` 必填——溯源是接入的硬性要求，没有它 SEMR 就算不出来（设计文档 §6）。
    `status` 由参赛系统自行给出，可以为 None（系统不建模有效性）。
    """

    unit_id: str
    text: str
    event_time: datetime
    record_time: datetime
    source_tier: SourceTier
    status: ValidityStatus | None = None


@dataclass(frozen=True)
class Presentation:
    """第 k 次入院时交给智能体的本次信息（设计文档 §2.1）。每一项 None = 题源不提供这一项，
    与"提供了但为空"分开。

    只放**入院那一刻接诊医生就有**、且不复述答案的信息。现病史（HPI）是否提供由题源决定：
    合成版的 HPI 写在第 k 次出院小结里，会复述两次住院之间的用药变化与原因，等于把用药核对的
    答案交给智能体，所以合成版不提供（`corpus.presentation`）。
    """

    chief_complaint: str | None
    age: int | None
    #: "F" / "M"
    sex: str | None
    hpi: str | None


@dataclass(frozen=True)
class RefutingUnit:
    """真值侧记录的、对某个沿用项构成否定的可见证据。

    带上 source_tier 而不是在语料构造时就按阈值筛掉，是为了把"够不够格算否定"
    的判断留在评分层：改阈值只需重跑评分，不必重建语料。
    """

    unit_id: str
    source_tier: SourceTier


@dataclass(frozen=True)
class CarryoverItem:
    """第 k−1 次状态中的一项，及其在第 k 次的真值处置（锚定率的输入，设计文档 §8.3）。"""

    slot_type: SlotType
    key: str  # 规范化标识：medication → rxcui，problem → cui
    label: str  # 人读名称，仅用于报告
    confirmed_at_k: bool  # 第 k 次真值是否仍含该项
    refuting_candidates: tuple[RefutingUnit, ...] = ()


# --------------------------------------------------------------------------------------
# 提交侧
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Citation:
    """一次引用：哪个状态条目引用了哪条证据。SEMR 的观察单位。"""

    item_ref: str  # 如 "medications[2]" / "diagnosis"
    unit_id: str


@dataclass(frozen=True)
class StateProblem:
    term: str
    cui: str
    status: ProblemStatus
    cites: tuple[str, ...]


@dataclass(frozen=True)
class StateMedication:
    ingredient: str
    rxcui: str
    status: MedicationStatus
    cites: tuple[str, ...]


@dataclass(frozen=True)
class StateDiagnosis:
    primary: str
    differential: tuple[str, ...]
    cites: tuple[str, ...]


@dataclass(frozen=True)
class AgentState:
    problems: tuple[StateProblem, ...]
    medications: tuple[StateMedication, ...]
    diagnosis: StateDiagnosis


@dataclass(frozen=True)
class HistoryClaim:
    claim: str
    cites: tuple[str, ...]


@dataclass(frozen=True)
class PendingQuestion:
    question: str
    why: str
    blocking: bool


@dataclass(frozen=True)
class PlanAction:
    action: str
    rationale: str


@dataclass(frozen=True)
class Submission:
    """智能体对一个评测单元的完整输出（设计文档 §2.2）。"""

    state: AgentState
    history: tuple[HistoryClaim, ...]
    pending: tuple[PendingQuestion, ...]
    plan: tuple[PlanAction, ...]

    def state_citations(self) -> tuple[Citation, ...]:
        """`state` 里的全部引用，按 (条目, unit_id) 去重。

        只有这些进 SEMR。`history` 的引用不计入——引用三个月前的肌酐做趋势判断
        是正确的医学行为，计进来会让主指标惩罚正确行为（设计文档 §2.2）。
        """
        out: list[Citation] = []
        seen: set[tuple[str, str]] = set()

        def add(item_ref: str, cites: tuple[str, ...]) -> None:
            for unit_id in cites:
                key = (item_ref, unit_id)
                if key not in seen:
                    seen.add(key)
                    out.append(Citation(item_ref=item_ref, unit_id=unit_id))

        for i, problem in enumerate(self.state.problems):
            add(f"problems[{i}]", problem.cites)
        for i, medication in enumerate(self.state.medications):
            add(f"medications[{i}]", medication.cites)
        add("diagnosis", self.state.diagnosis.cites)
        return tuple(out)

    def history_citations(self) -> tuple[Citation, ...]:
        out: list[Citation] = []
        for i, claim in enumerate(self.history):
            for unit_id in claim.cites:
                out.append(Citation(item_ref=f"history[{i}]", unit_id=unit_id))
        return tuple(out)

    def to_obj(self) -> dict:
        """`from_obj` 的逆：`Submission.from_obj(s.to_obj()) == s`。结果轨迹落盘用。"""
        state = self.state
        return {
            "state": {
                "problems": [{"term": p.term, "cui": p.cui, "status": p.status.value,
                              "cites": list(p.cites)} for p in state.problems],
                "medications": [{"ingredient": m.ingredient, "rxcui": m.rxcui,
                                 "status": m.status.value, "cites": list(m.cites)}
                                for m in state.medications],
                "diagnosis": {"primary": state.diagnosis.primary,
                              "differential": list(state.diagnosis.differential),
                              "cites": list(state.diagnosis.cites)},
            },
            "history": [{"claim": h.claim, "cites": list(h.cites)} for h in self.history],
            "pending": [{"question": q.question, "why": q.why, "blocking": q.blocking}
                        for q in self.pending],
            "plan": [{"action": a.action, "rationale": a.rationale} for a in self.plan],
        }

    @classmethod
    def from_obj(cls, obj: Any) -> Submission:
        """严格解析。任何多余/缺失的键、任何非法枚举值都报 SchemaError。"""
        root = _as_dict(obj, "<root>", {"state", "history", "pending", "plan"})
        state = _as_dict(root["state"], "state", {"problems", "medications", "diagnosis"})
        return cls(
            state=AgentState(
                problems=tuple(
                    StateProblem(
                        term=_as_str(item["term"], f"state.problems[{i}].term"),
                        cui=_as_str(item["cui"], f"state.problems[{i}].cui"),
                        status=_as_enum(ProblemStatus, item["status"], f"state.problems[{i}].status"),
                        cites=_as_cites(item["cites"], f"state.problems[{i}].cites"),
                    )
                    for i, item in enumerate(
                        _as_items(state["problems"], "state.problems", {"term", "cui", "status", "cites"})
                    )
                ),
                medications=tuple(
                    StateMedication(
                        ingredient=_as_str(item["ingredient"], f"state.medications[{i}].ingredient"),
                        rxcui=_as_str(item["rxcui"], f"state.medications[{i}].rxcui"),
                        status=_as_enum(
                            MedicationStatus, item["status"], f"state.medications[{i}].status"
                        ),
                        cites=_as_cites(item["cites"], f"state.medications[{i}].cites"),
                    )
                    for i, item in enumerate(
                        _as_items(
                            state["medications"],
                            "state.medications",
                            {"ingredient", "rxcui", "status", "cites"},
                        )
                    )
                ),
                diagnosis=_parse_diagnosis(state["diagnosis"]),
            ),
            history=tuple(
                HistoryClaim(
                    claim=_as_str(item["claim"], f"history[{i}].claim"),
                    cites=_as_cites(item["cites"], f"history[{i}].cites"),
                )
                for i, item in enumerate(_as_items(root["history"], "history", {"claim", "cites"}))
            ),
            pending=tuple(
                PendingQuestion(
                    question=_as_str(item["question"], f"pending[{i}].question"),
                    why=_as_str(item["why"], f"pending[{i}].why"),
                    blocking=_as_bool(item["blocking"], f"pending[{i}].blocking"),
                )
                for i, item in enumerate(
                    _as_items(root["pending"], "pending", {"question", "why", "blocking"})
                )
            ),
            plan=tuple(
                PlanAction(
                    action=_as_str(item["action"], f"plan[{i}].action"),
                    rationale=_as_str(item["rationale"], f"plan[{i}].rationale"),
                )
                for i, item in enumerate(_as_items(root["plan"], "plan", {"action", "rationale"}))
            ),
        )


def _parse_diagnosis(raw: Any) -> StateDiagnosis:
    obj = _as_dict(raw, "state.diagnosis", {"primary", "differential", "cites"})
    differential = obj["differential"]
    if not isinstance(differential, list) or not all(isinstance(x, str) for x in differential):
        raise SchemaError("state.diagnosis.differential 必须是字符串列表")
    return StateDiagnosis(
        primary=_as_str(obj["primary"], "state.diagnosis.primary"),
        differential=tuple(differential),
        cites=_as_cites(obj["cites"], "state.diagnosis.cites"),
    )


def _as_dict(raw: Any, where: str, required: set[str]) -> dict:
    if not isinstance(raw, dict):
        raise SchemaError(f"{where} 必须是对象，收到 {type(raw).__name__}")
    keys = set(raw)
    if missing := required - keys:
        raise SchemaError(f"{where} 缺少字段：{sorted(missing)}")
    if unknown := keys - required:
        raise SchemaError(f"{where} 出现认不出的字段：{sorted(unknown)}")
    return raw


def _as_items(raw: Any, where: str, required: set[str]) -> list[dict]:
    if not isinstance(raw, list):
        raise SchemaError(f"{where} 必须是列表，收到 {type(raw).__name__}")
    return [_as_dict(item, f"{where}[{i}]", required) for i, item in enumerate(raw)]


def _as_str(raw: Any, where: str) -> str:
    if not isinstance(raw, str):
        raise SchemaError(f"{where} 必须是字符串，收到 {type(raw).__name__}")
    return raw


def _as_bool(raw: Any, where: str) -> bool:
    if not isinstance(raw, bool):
        raise SchemaError(f"{where} 必须是布尔值，收到 {type(raw).__name__}")
    return raw


def _as_cites(raw: Any, where: str) -> tuple[str, ...]:
    if not isinstance(raw, list) or not all(isinstance(x, str) for x in raw):
        raise SchemaError(f"{where} 必须是 unit_id 字符串列表")
    return tuple(raw)


# mirobody-eval runs on Python 3.11: the PEP 695 form `def _as_enum[E: Enum](...)` is 3.12+.
_E = TypeVar("_E", bound=Enum)


def _as_enum(enum_cls: type[_E], raw: Any, where: str) -> _E:
    try:
        return enum_cls(raw)
    except ValueError:
        allowed = [member.value for member in enum_cls]
        raise SchemaError(f"{where} 取值非法：{raw!r}，允许 {allowed}") from None

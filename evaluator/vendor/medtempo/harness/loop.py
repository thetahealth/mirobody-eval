"""单元执行循环：驱动智能体跑完一个评测单元，产出可评分的提交与轨迹。

循环刻意做得很薄。它只管五件事：把证据灌进记忆、把工具结果递回去、数调用次数、
严格解析提交，以及在记忆臂（原始 unit_id）与智能体（短别名）之间做编号翻译。
推理、提示词、上下文管理全在智能体那边——harness 管得越多，
测出来的就越是 harness 的能力而不是被测系统的能力。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime

from evaluator.vendor.medtempo.config import RunConfig
from evaluator.vendor.medtempo.harness.contract import (
    Agent,
    GuidedMemory,
    Memory,
    Observation,
    RecallAction,
    SubmitAction,
    TokenCounter,
)
from evaluator.vendor.medtempo.harness.evidence import assign_aliases, billable_text, present
from evaluator.vendor.medtempo.schema import Evidence, EvidenceUnit, Presentation, Submission


class RunError(RuntimeError):
    """单元执行失败。失败即失败，不降级成一个"尽力而为"的提交。"""


@dataclass(frozen=True)
class RecallTrace:
    query: str
    #: 原始 unit_id，不是模型看到的别名——轨迹要能直接对回语料。
    unit_ids: tuple[str, ...]
    #: 这次调用时单元预算已经见底，返回必然是空的。记下来是为了让"没查到"与
    #: "没预算了"在轨迹里分得开——两者的含义完全不同。
    budget_exhausted: bool
    #: 这次调用之前单元还剩的证据预算（字符），与智能体在 Observation 里看到的是同一个数
    budget_left: int
    #: 这次返回的证据按同一口径计了多少预算
    cost: int


@dataclass(frozen=True)
class RunRecord:
    #: cites 已映射回原始 unit_id，评分侧直接用（见 `_resolve_cites`）。
    submission: Submission
    recalls: tuple[RecallTrace, ...]
    #: 目录（`GuidedMemory.guide`）计入单元预算的量；不提供目录的臂为 0。
    guide_tokens: int

    @property
    def recall_calls(self) -> int:
        return len(self.recalls)


def run_unit(
    agent: Agent,
    memory: Memory,
    units: Sequence[EvidenceUnit],
    presentation: Presentation,
    as_of: datetime,
    run_config: RunConfig,
    count_tokens: TokenCounter = len,
    recalls: list[RecallTrace] | None = None,
) -> RunRecord:
    """跑完一个评测单元。

    `as_of` 与 `units` 都由语料层给定：可见范围在构造时就已物化，这里不做任何时间过滤
    （设计文档 §10.2——运行时过滤一旦有 bug 就是静默泄漏，事后查不出来）。

    超出 recall 次数上限直接报错，不静默截断：静默截断会让"没查够"伪装成
    "查了但没用对"，而这两件事正是本基准要分开的。

    别名表只由 `units` 决定（`evidence.assign_aliases`），记忆臂在 `ingest` 里由同一份列表
    算出同一张表，所以 harness 计的预算与臂内裁剪的预算是同一个口径。

    提供目录的臂（`GuidedMemory`），目录在 `ingest` 后取一次、先从单元预算里扣掉；
    目录本身就超出单元预算时报错——那时任何 recall 都只能空手而归，跑下去没有意义。
    """
    aliases = assign_aliases(units)
    memory.ingest(units)
    # 目录从证据派生，计入单元预算（见 `contract.GuidedMemory`）。不提供目录的臂不计费，
    # 预算与提示词都与没有这项能力之前逐字一致。
    guide = memory.guide() if isinstance(memory, GuidedMemory) else ""
    guide_tokens = count_tokens(guide) if guide != "" else 0
    if guide_tokens > run_config.unit_budget_tokens:
        raise RunError(
            f"目录本身就有 {guide_tokens}，超出单元预算 {run_config.unit_budget_tokens}"
        )

    # 调用方传进来的列表就地追加：单元中途失败时，失败之前的检索轨迹仍在调用方手里（结果轨迹要记）
    recalls = [] if recalls is None else recalls
    recalled: tuple[Evidence, ...] = ()
    #: 已经交到智能体手上的别名 → 原始 unit_id。只认展示过的：别名短而有规律，
    #: 没展示过的别名是猜出来的，必须照旧算编造（见 `_resolve_cites`）。
    shown: dict[str, str] = {}
    budget_left = run_config.unit_budget_tokens - guide_tokens

    while True:
        remaining = run_config.max_recall_calls - len(recalls)
        action = agent.next_action(
            Observation(
                presentation=presentation,
                recalled=recalled,
                recalls_left=remaining,
                evidence_budget_left=budget_left,
                guide=guide,
            )
        )
        match action:
            case RecallAction(query=query):
                if remaining <= 0:
                    raise RunError(
                        f"recall 调用已达上限 {run_config.max_recall_calls} 次，智能体仍未提交"
                    )
                # 单次上限与单元剩余取小：没有后半句，调用次数多的臂就能拿到更多证据，
                # "同一预算下比较"是假的（2026-10-04 真实跑暴露，见 configs/run.toml）。
                allowance = min(run_config.budget_tokens, budget_left)
                evidence = (
                    tuple(memory.recall(query, as_of, allowance)) if allowance > 0 else ()
                )
                try:
                    presented = tuple(present(e, aliases) for e in evidence)
                except ValueError as exc:
                    raise RunError(f"记忆臂返回了可见列表之外的证据：{exc}") from exc
                cost = sum(count_tokens(billable_text(e)) for e in presented)
                recalls.append(
                    RecallTrace(
                        query=query,
                        unit_ids=tuple(e.unit_id for e in evidence),
                        budget_exhausted=allowance <= 0,
                        budget_left=budget_left,
                        cost=cost,
                    )
                )
                budget_left -= cost
                shown.update(
                    (p.unit_id, e.unit_id) for p, e in zip(presented, evidence, strict=True)
                )
                recalled = presented
            case SubmitAction(payload=payload):
                return RunRecord(
                    submission=_resolve_cites(Submission.from_obj(payload), shown),
                    recalls=tuple(recalls),
                    guide_tokens=guide_tokens,
                )
            case _:
                raise RunError(f"智能体返回了认不出的动作：{action!r}")


def _resolve_cites(submission: Submission, shown: Mapping[str, str]) -> Submission:
    """把提交里所有 cites 从别名映射回原始 unit_id，评分侧（`evaluation/`）因此无需知道别名。

    映射不到的 cite **原样保留**：评分侧会把它算成编造（不在真值表里），这正是它该得的
    读数；吞掉它等于替模型抹掉一次编造。只认本次实际展示过的别名——别名可猜，
    猜中一个没看过的别名不等于引用了证据。

    逐一列出 `Submission` 里每个带 cites 的字段；schema 新增带 cites 的字段时这里必须同步，
    否则那处引用会以别名形态流到评分侧、被整批记成编造。
    """

    def resolve(cites: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(shown.get(cite, cite) for cite in cites)

    state = submission.state
    return replace(
        submission,
        state=replace(
            state,
            problems=tuple(replace(p, cites=resolve(p.cites)) for p in state.problems),
            medications=tuple(replace(m, cites=resolve(m.cites)) for m in state.medications),
            diagnosis=replace(state.diagnosis, cites=resolve(state.diagnosis.cites)),
        ),
        history=tuple(replace(h, cites=resolve(h.cites)) for h in submission.history),
    )

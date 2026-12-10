"""参赛记忆系统的接入契约（设计文档 §6）。

契约只有两个方法，刻意保持最小：接入成本越低，能进阵容的系统越多，基准越有说服力。

三条硬性要求，违反其一该臂的 SEMR 就不可比：

- 返回的每条 `Evidence` 必须带 `unit_id`。不能溯源的系统（如纯摘要式滚动摘要）
  产不出引用，其 SEMR 报 None（不适用），单列说明，**不报 0**。
- `as_of` 由框架传入，参赛系统不得自行决定可见范围——可见性已在语料构造时物化，
  运行时过滤一旦有 bug 就是静默泄漏，事后查不出来（设计文档 §10.3）。
- `budget_tokens` 统一。不设预算的比较等于比谁塞得多。

预算按模型实际看到的文本计：每条证据按 `harness.evidence` 的紧凑格式、用**本单元内的短别名**
渲染后计费。接入方在 `ingest` 里用 `evidence.assign_aliases(units)` 取别名表、在 `recall` 里用
`evidence.fit_to_budget` 裁剪即可；返回的 `Evidence` 仍带原始 unit_id，换别名是 harness 的事。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol, runtime_checkable

from evaluator.vendor.medtempo.schema import Evidence, EvidenceUnit, Presentation

#: 计 token 的函数。没有默认实现是刻意的——token 数是测量口径的一部分，
#: 用哪个分词器必须由调用方显式决定，不能由库偷偷替你选一个近似值。
TokenCounter = Callable[[str], int]


@runtime_checkable
class Memory(Protocol):
    """一个患者、一个评测单元的记忆。每个单元用全新实例，不跨单元复用。"""

    def ingest(self, units: Sequence[EvidenceUnit]) -> None:
        """灌入第 1…k−1 次住院的全部可见证据单元。只调用一次。"""

    def recall(self, query: str, as_of: datetime, budget_tokens: int) -> Sequence[Evidence]:
        """按查询取证据。可被智能体多轮调用，返回总量受 budget_tokens 约束。

        不看 query 的臂连续调用时必须往后翻页（`evidence.PageCursor`），不能每次从头重给：
        harness 每次都按返回量计费，重给同一批既白扣单元预算，又让单次上限以外的部分永远拿不到。
        """


@runtime_checkable
class GuidedMemory(Memory, Protocol):
    """可选能力：`ingest` 之后给智能体一份目录（设计文档 §6.2）。

    不并进 `Memory`，是为了让基本契约仍只有两个方法——不提供目录的臂什么都不用改。
    `run_unit` 在 `ingest` 之后取一次，**按字符计入单元预算**：目录是从证据派生的信息，
    不计费就等于这一臂在预算之外白拿了一份证据摘要。
    """

    def guide(self) -> str:
        """目录文本。只许用证据单元的元数据与计数，不得含任何有效状态或真值信息。"""


# --------------------------------------------------------------------------------------
# 智能体侧
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Observation:
    """交给智能体的一次观察。

    `recalled` 只装**最近一次** recall 的返回，不做累积：智能体自己维护上下文，
    harness 只负责把工具结果递回去并把全过程记进轨迹。

    `recalled` 里每条的 `unit_id` 已是本单元内的短别名（`evidence.present`），不是原始
    unit_id。智能体在 cites 里填的也是别名，由 `loop.run_unit` 在评分前映射回原始 id。
    """

    #: 第 k 次入院的本次信息。哪几项给、哪几项不给由题源决定（`schema.Presentation`）
    presentation: Presentation
    recalled: tuple[Evidence, ...]
    recalls_left: int
    #: 本单元还能返回多少证据。告诉智能体而不是静默截断——它才知道该收手去提交。
    evidence_budget_left: int
    #: 记忆臂的目录（`GuidedMemory.guide`），没有就是空串。与本次信息一样每轮都带，
    #: 由智能体决定只在首轮放进提示词。
    guide: str


@dataclass(frozen=True)
class RecallAction:
    query: str


@dataclass(frozen=True)
class SubmitAction:
    """提交原始 JSON 对象。由 harness 严格解析——智能体不负责保证结构合法。"""

    payload: Any


Action = RecallAction | SubmitAction


class Agent(Protocol):
    """被评测的智能体。LLM 智能体与测试用的脚本智能体实现同一个接口。"""

    def next_action(self, observation: Observation) -> Action: ...

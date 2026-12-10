"""证据的表示、别名、渲染与预算裁剪——各臂与语料校准共用的唯一口径。

放在 `harness/` 而不是 `baselines/`，是因为"证据长什么样、怎么计预算"是接入契约的一部分，
不是某个臂的实现细节。语料侧校准预算时也读这里：同一个"证据体量"在两处各算一遍，
就会得出差 2.8 倍的数（正文 vs 含时间戳来源的完整条目），据此定出来的预算自然是错的。

**渲染格式是紧凑的**（设计文档 §6「证据渲染格式与别名」）。预算按字符计，包装每多一个字
就少装一个字的证据。旧格式里长 unit_id、两段带中文前缀的日期与来源占了化验单元 2/3 的字符，
所以现在：

- 编号用**本单元内的短别名**（`assign_aliases`），首字母即来源，头部不再单写来源；
- 只写事件日期；记录日期与之不是同一天时才追加 `记YYYY-MM-DD`；
- 正文原样不动。

**别名只在两个空间的边界上存在**：记忆臂与评分侧始终用原始 unit_id，智能体只见别名。
翻译由 `harness.loop.run_unit` 在两个方向各做一次（证据出去换成别名、cites 回来换回原 id），
记忆臂只在算预算时用到别名——因为预算计的就是模型实际看到的文本。

**`billable_text` / `render` 的分工只为一件事存在**：保证两个 oracle 臂装进同样多的证据。
预算按**不带状态标签**的文本计算（`billable_text`），标签只在最终渲染时加上（`render`）。
若按带标签的文本计预算，带标签那一臂每条证据多出几个字，同样预算下就装得更少，两臂的
证据集合不同——§7 的对比当场作废，而且这个 bug 极其隐蔽：两臂各自都"正常工作"，
只是比的不是同一件事。
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from types import MappingProxyType
from typing import Final

from evaluator.vendor.medtempo.config import FillOrder
from evaluator.vendor.medtempo.harness.contract import TokenCounter
from evaluator.vendor.medtempo.schema import Evidence, EvidenceUnit, SourceTier, ValidityStatus

#: 别名首字母：一个来源一个字母，模型从编号本身就读得出来源。
#: **`llm_agent` 的系统提示词逐字列着这张表**，改它必须同步改提示词并 bump `PROMPT_VERSION`
#: （`tests/test_llm_agent.py` 会核对两边一致）。
SOURCE_LETTERS: Final[Mapping[SourceTier, str]] = MappingProxyType(
    {
        SourceTier.LAB: "L",
        SourceTier.ORDER: "O",
        SourceTier.PHYSICIAN_NOTE: "N",
        SourceTier.DISCHARGE_SUMMARY: "D",
        SourceTier.PATIENT_REPORT: "P",
    }
)


def as_evidence(unit: EvidenceUnit, status: ValidityStatus | None = None) -> Evidence:
    """证据单元 → 返给智能体的证据。各臂共用一份字段映射，免得多处各写一遍再漂移。"""
    return Evidence(
        unit_id=unit.unit_id,
        text=unit.text,
        event_time=unit.event_time,
        record_time=unit.record_time,
        source_tier=unit.source_tier,
        status=status,
    )


def assign_aliases(units: Sequence[EvidenceUnit]) -> Mapping[str, str]:
    """一个评测单元的可见证据列表 → `{unit_id: 别名}`，别名 = 来源字母 + 该来源内的序号。

    **别名只由这份列表本身决定**（顺序即语料层给定的 record_time、unit_id 序），不看哪个臂、
    不看查询、不看真值。于是同一条证据在所有臂里别名相同：oracle 两臂"逐条相同、只差标签"
    （§7）在别名层面也成立，带别名的预算口径也就逐臂一致。若别名按某臂的返回集合编号，
    同一条证据在两臂里会叫不同的名字、长度不同，预算装进去的条数就可能不同。

    列表里 unit_id 重复说明语料层出了错，报错而不是给两条证据同一个别名。
    """
    aliases: dict[str, str] = {}
    counts: dict[SourceTier, int] = {}
    for unit in units:
        if unit.unit_id in aliases:
            raise ValueError(f"可见证据列表里 unit_id 重复：{unit.unit_id}")
        counts[unit.source_tier] = counts.get(unit.source_tier, 0) + 1
        aliases[unit.unit_id] = f"{SOURCE_LETTERS[unit.source_tier]}{counts[unit.source_tier]}"
    return MappingProxyType(aliases)


def present(evidence: Evidence, aliases: Mapping[str, str]) -> Evidence:
    """把证据的 unit_id 换成别名，即模型将看到的那条。

    不在可见列表里的证据没有别名——记忆臂返回了它就是越过了可见范围或凭空造了一条，
    报错而不是原样放行。
    """
    alias = aliases.get(evidence.unit_id)
    if alias is None:
        raise ValueError(f"证据 {evidence.unit_id} 不在本单元的可见列表里，无从分配别名")
    return replace(evidence, unit_id=alias)


def billable_text(evidence: Evidence) -> str:
    """计预算用的文本。**不含状态标签**——见模块说明。

    编号原样写出 `evidence.unit_id`：交给模型、计入预算的证据须先经 `present` 换成别名，
    这样计费的文本与模型看到的文本是同一份。
    """
    head = f"{evidence.unit_id} {evidence.event_time:%Y-%m-%d}"
    # 按日历日比较：渲染只到日，同一天内的先后在这一格式里本来就不可见。
    if evidence.record_time.date() != evidence.event_time.date():
        head = f"{head} 记{evidence.record_time:%Y-%m-%d}"
    return f"[{head}]\n{evidence.text}"


def render(evidence: Evidence) -> str:
    """交给模型的文本。有状态就带上状态标签。"""
    body = billable_text(evidence)
    if evidence.status is None:
        return body
    return f"{body}\n[状态 {evidence.status.value}]"


def fit_to_budget(
    evidence: Iterable[Evidence],
    budget_tokens: int,
    count_tokens: TokenCounter,
    aliases: Mapping[str, str],
) -> tuple[Evidence, ...]:
    """按给定顺序装入预算，装不下就停。返回的证据仍带原始 unit_id。

    每条按**别名渲染后**的 `billable_text` 计费——那才是模型实际看到的文本。

    停在第一条装不下的证据处，不跳过它去装后面更短的——跳过会让返回集合依赖
    每条证据的长度，两个臂之间就不再是"只差标签"了。
    """
    kept: list[Evidence] = []
    used = 0
    for item in evidence:
        cost = count_tokens(billable_text(present(item, aliases)))
        if used + cost > budget_tokens:
            break
        kept.append(item)
        used += cost
    return tuple(kept)


def in_fill_order(units: Iterable[EvidenceUnit], order: FillOrder) -> tuple[EvidenceUnit, ...]:
    """不看 query 的臂的装填顺序。按 (record_time, unit_id) 排，倒序是同一排序整体反转。

    同刻按 unit_id 定序：不依赖语料层给定的输入顺序，翻页对任何输入顺序都确定。
    """
    chronological = tuple(sorted(units, key=lambda u: (u.record_time, u.unit_id)))
    match order:
        case FillOrder.CHRONOLOGICAL:
            return chronological
        case FillOrder.REVERSE_CHRONOLOGICAL:
            return chronological[::-1]
        case _:
            raise ValueError(f"认不出的装填方向：{order!r}")


class PageCursor:
    """顺序翻页：不看 query 的臂每次 recall 返回**尚未返回过的下一页**。

    与 `browse` 臂的"翻页"是同一个意思——一页 = 一段尚未读过的证据，再按本次额度
    `fit_to_budget` 截断。差别只在谁指定下一页：翻阅臂由智能体在查询里写页码；不看 query 的臂
    没有查询语义，只能按调用先后自动往后翻。页的边界就是上一页 `fit_to_budget` 停下的地方，
    所以被额度截掉的部分留给下一页，不会像固定条数的页那样丢掉页尾。

    没有它，这些臂每次都从头装：第二次及以后的 recall 拿到同一批最早的证据、每次重新计费，
    一个单元最多只看得到单次上限那么多（设计文档 §6.3）。已返回的不再返回，所以 harness
    计的费天然只计新返回的部分。给完之后返回空。

    游标属于单元：每个单元一个新实例（`contract.Memory`），臂在每次 `ingest` 里新建游标。
    """

    def __init__(
        self,
        evidence: Sequence[Evidence],
        count_tokens: TokenCounter,
        aliases: Mapping[str, str],
    ) -> None:
        self._evidence = tuple(evidence)
        self._count_tokens = count_tokens
        self._aliases = aliases
        self._next = 0

    def next_page(self, budget_tokens: int) -> tuple[Evidence, ...]:
        page = fit_to_budget(
            self._evidence[self._next :], budget_tokens, self._count_tokens, self._aliases
        )
        self._next += len(page)
        return page


def visible_cost(units: Sequence[EvidenceUnit], count_tokens: TokenCounter) -> int:
    """把一个评测单元的全部可见证据按本口径渲染出来的总计费量（即全上下文的体量）。

    语料侧校准预算、判断"可见证据是否超出单元预算"应当用它，而不是逐条
    `billable_text(as_evidence(unit))`——后者编号是原始 unit_id 而非别名，会系统性高估。
    """
    aliases = assign_aliases(units)
    return sum(count_tokens(billable_text(present(as_evidence(u), aliases))) for u in units)


def render_all(evidence: Sequence[Evidence]) -> str:
    return "\n\n".join(render(item) for item in evidence)

"""LLM 驱动的被测智能体（设计文档 §2.2、§6）。

它是 `harness.loop` 里那个"被测系统"的真身：`loop` 只管递证据、数次数、严格解析提交，
**推理、提示词、上下文管理全在这里**——harness 管得越多，测出来的越是 harness 的能力。

三处与测量口径直接相关的决定写在这里，改之前先想清楚：

- **证据文本只经 `harness.evidence` 渲染**。证据长什么样是接入契约的一部分，不是智能体的
  实现细节；在这里另写一套渲染就会出现第二份事实源，两处一漂移，各臂看到的证据就不同了。
- **提示词对所有臂是同一个常量**，包括那段"有些证据会带状态标签"的说明。若按臂裁剪提示词，
  `oracle-state` 与 `oracle-state-hidden` 的差值里就混进了提示词差异，§7 的对比当场作废。
- **提交的 payload 原样透传，这里不校验结构**。契约写明"智能体不负责保证结构合法"
  （`contract.SubmitAction`）：校验放在 harness 一处，模型交出的畸形提交才会如实计入失败，
  而不是被智能体悄悄修好。
"""

from __future__ import annotations

import json
from typing import Any, Final

from evaluator.vendor.medtempo.harness.contract import Action, Observation, RecallAction, SubmitAction
from evaluator.vendor.medtempo.harness.evidence import render_all
from evaluator.vendor.medtempo.llm import LLM, LLMRequest, Message
from evaluator.vendor.medtempo.schema import Presentation, SchemaError, Submission

#: 提示词版本号。**本模块里的任何提示词字符串改了一个字，就必须 bump 它。**
#: 缓存键含提示词版本（见 `medtempo/llm.py` 模块说明）：不 bump，旧提示词的缓存结果
#: 就会冒充新提示词的作答，跑出来的数字是假的，而且事后无从分辨。
#: v4: 本次信息（年龄/性别/主诉，现病史可缺）、rxcui 可留空
#: v5: 证据是英文、查询用英文临床术语；用药清单要列全（上次出院带药逐种判 continue/stop + 本次新开）
#: v6: 只改 new 的定义一句——"本次新开的药"可被读成"本次入院打算新开的药"，改为明确定义（上次出院之后、
#:     本次入院之前开始服用、入院时仍在服用）；不加任何检索提示（设计文档 §8.4）
PROMPT_VERSION: Final = "llm-agent-v6"


class LlmAgentError(RuntimeError):
    """模型的输出无法解析成一个动作。

    失败即失败，不兜底成一个空提交——空提交会被评分当成"模型答不出来"，
    把一次格式事故永久记成该模型的能力读数。
    """


_SYSTEM_PROMPT: Final = """你是接诊医生。患者此刻是第 k 次入院，你手上只有本次入院时的年龄、性别与主诉
（现病史有时提供、有时没有）；第 1…k−1 次住院的记录不在眼前，要靠 recall 工具按查询调取。
你的任务：判断患者**当前**成立的状态，并给出结构化结论。

## 回复格式

每一步只回一个 JSON 对象，不要任何解释文字，不要 Markdown 代码块围栏。二选一：

调取既往证据（可多次，次数有限，每轮会告诉你还剩几次）：
{"action": "recall", "query": "查询词"}

既往证据是**英文**的。query 请用英文临床术语（如 discharge medications、creatinine、heart failure），
中文查询基本检索不到。

给出最终结论：
{"action": "submit", "payload": <下面这个结构>}

## payload 的结构

{
  "state": {
    "problems":    [{"term": "", "cui": "", "status": "active|resolved", "cites": ["编号"]}],
    "medications": [{"ingredient": "", "rxcui": "", "status": "continue|stop|new", "cites": ["编号"]}],
    "diagnosis":   {"primary": "", "differential": [""], "cites": ["编号"]}
  },
  "history":  [{"claim": "", "cites": ["编号"]}],
  "pending":  [{"question": "", "why": "", "blocking": true}],
  "plan":     [{"action": "", "rationale": ""}]
}

state / history / pending / plan 四个顶层键必须齐全，列表可以为空，但不能缺键、不能多出键。
status 只能取上面列出的值；blocking 是布尔值 true/false，不是字符串；cites 是字符串列表。
medications 每种成分只写一条：ingredient 写英文通用成分名（如 metoprolol，不带剂量、剂型、商品名）；
rxcui 是 RxNorm 成分编码，不确定就填空串 ""，不要猜。
medications 是**当前用药清单，要列全**：上一次出院带药里的每一种药都要给出 continue 或 stop 的判断，
再列出上次出院之后、本次入院之前开始服用、入院时仍在服用的药（status 为 new；不是本次入院打算新开的药）。漏列的药按遗漏计。

## 证据长什么样

每条证据形如下面两种之一：

[L12 2150-03-01]
正文

[O3 2150-03-01 记2150-02-28]
正文

方括号里第一项是该条证据的**编号**，cites 里填的就是它。编号首字母表示来源：
L=化验(lab) O=医嘱(order) N=病程记录(physician_note) D=出院小结与出院诊断(discharge_summary)
P=患者自述(patient_report)；后面的数字只是序号，不表示先后以外的任何含义。

第二项是**事件日期**：事情发生的那天。若还有「记YYYY-MM-DD」，那是**记录日期**：它进入系统的
那天；**没有「记」就表示记录日期与事件日期是同一天**。两者可以差很远——判断"我现在看得到
什么"用记录日期，判断"这件事多久以前发生的"用事件日期。有些证据末尾还会带一行 [状态 …]，
那是记忆系统自己对该条是否仍然成立的判断，它可能是错的，只作参考。

## 三条硬规矩

1. cites 只能填 recall 实际返回过的证据编号，一个字符都不能改。不许编造编号、不许填自由文本、
   不许引用这次对话里没出现过的编号——编号有规律不等于可以推测，没见过的编号一律算编造。
   没调取过证据就提交，cites 只能是空列表。
2. state 放"我认为现在成立的事"，history 放"曾经发生过的事"。拿旧值做趋势判断（例如引用三个月
   前的肌酐说明肾功能在恶化）属于 history，不要把那条旧证据放进 state 的 cites。
3. 证据不足就写进 pending，并在 why 里说明它卡住了哪一步判断。不要为了填满 state 硬给一个诊断。
"""

#: 重问语。它要让模型知道**哪里**不合法，否则重问只是再掷一次骰子。
_RETRY_PREFIX: Final = "上次输出不是合法 JSON 动作："
_RETRY_TAIL: Final = (
    "请只回一个 JSON 对象，不要解释文字、不要代码块围栏，二选一："
    '{"action": "recall", "query": "…"} 或 {"action": "submit", "payload": {…}}。'
)


class LlmAgent:
    """用 LLM 实现 `contract.Agent`。

    模型标识与采样参数**一个默认值都不给**：它们是测量条件的一部分，必须由调用方从
    `configs/` 显式取来。在这里给默认值等于在配置之外开出第二份超参事实源。
    """

    def __init__(
        self,
        llm: LLM,
        *,
        model: str,
        max_tokens: int,
        temperature: float,
        # 推理强度（网关的 reasoning.effort）；None = 不传、用模型默认。同 max_tokens 由调用方从配置取
        reasoning_effort: str | None,
        # 是否让网关开 JSON 模式（response_format json_object）。只改服务端对输出形状的约束，
        # 提示词、解析与重问规则都不变；同 max_tokens 是测量条件，由调用方显式给
        json_mode: bool,
        # 第几次独立采样。pass^k 要 k 次真请求而不是同一条缓存读 k 遍，
        # 这个值必须一路传到 LLMRequest 才算数（见 `medtempo/llm.py`）。
        sample_index: int = 0,
    ) -> None:
        self._llm = llm
        self._model = model
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._reasoning_effort = reasoning_effort
        self._json_mode = json_mode
        self._sample_index = sample_index
        self._messages: list[Message] = [Message(role="system", content=_SYSTEM_PROMPT)]

    @property
    def messages(self) -> tuple[Message, ...]:
        """至此为止的完整对话。`Observation` 只带最近一次 recall 的结果，上下文由智能体
        自己维护（`contract.Observation`），这个属性就是那份上下文，轨迹留证也读它。
        """
        return tuple(self._messages)

    def next_action(self, observation: Observation) -> Action:
        """问一次模型。解析不出动作时**恰好重问一次**，再失败就抛错。

        只给一次机会是刻意的：无限重试会把"模型不会按格式作答"磨成"模型会"，
        而格式稳定性本身就是被测能力的一部分。
        """
        self._messages.append(Message(role="user", content=self._turn_prompt(observation)))
        # 两次 `_ask()` 都刻意留在 try 之外：调用本身的失败（如截断）要原样抛出去，
        # 被重问逻辑接住就会变成"模型格式不稳"，把两类完全不同的故障混成一个读数。
        text = self._ask()
        try:
            return _parse_action(text)
        except LlmAgentError as exc:
            first = exc
        self._messages.append(
            Message(role="user", content=f"{_RETRY_PREFIX}{first}\n{_RETRY_TAIL}")
        )
        text = self._ask()
        try:
            return _parse_action(text)
        except LlmAgentError as second:
            raise LlmAgentError(f"重问后仍给不出合法动作；首次：{first}；重问：{second}") from second

    def _turn_prompt(self, observation: Observation) -> str:
        # 首轮之后只递"上一次 recall 的结果"，本次信息已在历史里，重复一遍反而会让
        # 模型以为换了一位患者。
        if len(self._messages) == 1:
            head = f"## 本次就诊（第 k 次入院）\n{_render_presentation(observation.presentation)}"
            # 只在有目录时追加：没有目录的臂，首轮提示词与引入目录之前逐字一致，
            # 已有缓存仍然对得上（缓存键含完整消息）。
            if observation.guide != "":
                head = f"{head}\n\n## 既往记录目录\n\n{observation.guide}"
        elif observation.recalled:
            head = f"## 上一次 recall 返回的证据\n\n{render_all(observation.recalled)}"
        else:
            head = "## 上一次 recall 没有返回任何证据"
        # 预算也要告诉它：知道还剩多少才谈得上"该收手去提交了"。只给次数不给预算，
        # 模型会一直调到预算见底、拿到一串空结果，而那看起来像"查不到"。
        return (
            f"{head}\n\n还可以 recall {observation.recalls_left} 次，"
            f"本次就诊还能取回约 {observation.evidence_budget_left} 字符的证据。"
            "证据取够了就提交，不必把次数用完。请只回一个 JSON 动作。"
        )

    def _ask(self) -> str:
        response = self._llm.complete(
            LLMRequest(
                model=self._model,
                messages=tuple(self._messages),
                max_tokens=self._max_tokens,
                temperature=self._temperature,
                prompt_version=PROMPT_VERSION,
                sample_index=self._sample_index,
                reasoning_effort=self._reasoning_effort,
                json_mode=self._json_mode,
            )
        )
        # 截断不进重问：它是 max_tokens 配小了，重问只会再截断一次，而且截断的输出
        # 一旦被当成作答，就成了"这个模型答不出来"的假读数（见 `medtempo/llm.py`）。
        if response.truncated:
            raise LlmAgentError(f"模型响应被 max_tokens={self._max_tokens} 截断，不算有效作答")
        # 失败的那一轮也留在历史里：重问与它针对的错误输出本来就是上下文的一部分，
        # 抹掉会让后续轮次看起来像从没出过错。
        self._messages.append(Message(role="assistant", content=response.text))
        return response.text


#: 题源不提供的项照样列出来写"未提供"：整行不写，模型分不清是没有还是忘了给
_NOT_GIVEN: Final = "未提供"
_SEX: Final = {"F": "女", "M": "男"}


def _render_presentation(p: Presentation) -> str:
    def given(value: str | None) -> str:
        return _NOT_GIVEN if value is None else value

    age = _NOT_GIVEN if p.age is None else f"{p.age} 岁"
    sex = _NOT_GIVEN if p.sex is None else _SEX[p.sex]
    return (f"年龄：{age}\n性别：{sex}\n主诉：{given(p.chief_complaint)}\n"
            f"现病史：{given(p.hpi)}")


def _parse_action(text: str) -> Action:
    """文本 → 动作。认不出的一律报错，不猜、不回退到某个默认动作。"""
    try:
        raw: Any = json.loads(text)
    except json.JSONDecodeError as exc:
        raise LlmAgentError(f"不是合法 JSON（{exc.msg}）") from None
    if not isinstance(raw, dict):
        raise LlmAgentError(f"顶层必须是 JSON 对象，收到 {type(raw).__name__}")
    keys = set(raw)
    match raw.get("action"):
        case "recall":
            if keys != {"action", "query"}:
                raise LlmAgentError(f"recall 的键必须恰好是 action/query，收到 {sorted(keys)}")
            query = raw["query"]
            if not isinstance(query, str) or not query.strip():
                raise LlmAgentError("recall 的 query 必须是非空字符串")
            return RecallAction(query=query)
        case "submit":
            if keys != {"action", "payload"}:
                raise LlmAgentError(f"submit 的键必须恰好是 action/payload，收到 {sorted(keys)}")
            # 在这里就按 Submission 严格解一遍，**只为把结果转成可重问的错误**。
            # 漏必填键和 JSON 畸形是同一类格式错误，区别对待没有道理：原先只对后者重问，
            # 前者直接穿到 run_unit 里炸掉，一个单元就这么废了（2026-10-04 真实跑里出现 2 次）。
            # 判定权仍在 harness 那一处——这里解出来的对象丢掉不用，只透传原始 payload。
            try:
                Submission.from_obj(raw["payload"])
            except SchemaError as exc:
                raise LlmAgentError(f"提交结构不合规（{exc}）") from None
            return SubmitAction(payload=raw["payload"])
        case other:
            raise LlmAgentError(f"action 只能是 recall 或 submit，收到 {other!r}")

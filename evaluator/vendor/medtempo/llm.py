"""LLM 调用的契约。实现在 `providers.py`。

**只定义类型，不含任何网络代码**——这样 `harness/llm_agent.py` 可以用假 LLM 测，
`make gates` 不碰网络也不花钱。

两条方法学纪律写在这里，因为它们决定了数字可不可信：

- **提示词就是测量仪器**。缓存键必须含提示词内容与模型标识；改提示词就必须让旧缓存失效，
  否则新提示词配旧结果，数字是假的。
- **不完整的结果不进缓存**。被截断、解析失败、报错的响应一律不缓存，否则一次网络抖动
  会被永久固化成"这个模型答不出来"。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class LLMError(RuntimeError):
    """调用失败。失败即失败，不降级成空字符串——空响应会被当成"模型不会答"。"""


@dataclass(frozen=True)
class Message:
    role: str  # system | user | assistant
    content: str


@dataclass(frozen=True)
class LLMRequest:
    model: str
    messages: tuple[Message, ...]
    max_tokens: int
    temperature: float = 0.0

    #: 提示词版本号。改了提示词就 bump 它，旧缓存随之失效（见模块说明）。
    prompt_version: str = "v1"

    #: 第几次独立采样。**必须参与缓存键**，否则 pass^k 的 k 次采样会全部命中同一条
    #: 缓存、一致性必然报 100%——一个完全由缓存造出来的假数。设计文档 §8.7 要报
    #: pass^3，这个字段就是让它成立的前提。
    sample_index: int = 0

    #: 推理强度（OpenAI 兼容网关的 `reasoning.effort`：low / medium / high）。None = 不传，用模型默认。
    #: 会自适应长思考的模型（审阅长病史时一次几万推理 token）靠它控成本；它改变输出，所以进缓存键。
    reasoning_effort: str | None = None

    #: JSON 模式（OpenAI 兼容网关的 `response_format: {"type": "json_object"}`）：让服务端约束输出为
    #: 一个 JSON 对象。它改变输出，所以打开时进缓存键；关闭时请求体与缓存键都与没有这个字段时逐字节相同。
    json_mode: bool = False


@dataclass(frozen=True)
class LLMResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    cached: bool
    #: 响应因长度上限被截断。截断的输出不得进缓存，也不该当成有效作答。
    truncated: bool = False


class LLM(Protocol):
    def complete(self, request: LLMRequest) -> LLMResponse: ...

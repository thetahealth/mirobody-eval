"""
MirobodyTargetAgent — the system under test is a self-hosted mirobody deployment

Registered name: "mirobody"

This is the other half of a line in the mirobody README: "we don't say 'trust us', we ship the
eval". Before it, none of this repository's targets was mirobody — there were base models and a
few RAG systems, but not mirobody itself, so a score here said something about ESL-Bench, not
about mirobody.

Flow, all over the deployment's public HTTP API (`evaluator.utils.mirobody_http`):
1. `POST /password/login` as the case's `user_email`, an account an ingester created with the
   shared synthetic password, holding that case's data
2. `POST /api/chat` with the question, and `as_of` when the case pins "today"
3. Accumulate the SSE `text` blocks into the reply and record each `tool_call` name

No database connection, no JWT signing and no import of the engine: the deployment is reached
the way any client reaches it, so this target runs on the same Python as the rest of the repo.

`as_of` is mirobody's eval-only clock pin: the agent's "now" for the turn becomes that date.
A deployment honours it only with `EVAL_AS_OF_ENABLED` set and refuses the turn otherwise,
which this target reports rather than letting the question be answered against the real clock.

Infrastructure parameters come from the environment, not the config:
- `MIROBODY_BASE_URL`  Deployment address (default http://localhost:18080)
- `MIROBODY_TIMEOUT`   Seconds per turn. Unset, the framework-wide `AGENT_LLM_TIMEOUT` applies
                       (default 840) — one turn is one `/api/chat`, inside which the deployment
                       runs its whole agent loop (measured at 61 LLM calls / 567 s on a heavy
                       question), so this budget must be larger than a single call's, not smaller
- `MIROBODY_PROVIDER`  Override the agent's LLM provider. Empty uses the deployment's default
"""

import json
import logging
import os
import uuid
from typing import Literal, Optional

import aiohttp
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.messages.ai import UsageMetadata
from pydantic import BaseModel, ConfigDict, Field

from evaluator.core.interfaces.abstract_target_agent import AbstractTargetAgent
from evaluator.core.schema import SessionInfo, TargetAgentReaction, TestAgentAction
from evaluator.utils.config import get_agent_llm_timeout
from evaluator.utils.mirobody_http import MirobodyHTTP, MirobodyHTTPError
from evaluator.utils import mirobody_stack

logger = logging.getLogger(__name__)

# mirobody's chat is SSE; each event is `data: {json}\n\n` (`mirobody/agent/wire/blocks.py`).
_SSE_PREFIX = "data:"


# ============================================================
# 配置模型
# ============================================================


class MirobodyTargetInfo(BaseModel):
    """Self-hosted mirobody target configuration"""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "_comment": "A local mirobody, asked as an ingested account on the day the case pins",
                    "type": "mirobody",
                    "user_email": "phia-c0abed8-u41@mirobody-eval.test",
                    "as_of": "2023-10-29",
                },
            ],
        },
    )
    type: Literal["mirobody"] = Field(description="Target type")
    user_email: Optional[str] = Field(None, description="Account the question is asked as (created by an ingester)")
    as_of: Optional[str] = Field(None, description="Pin the agent's 'today' to this ISO date (needs EVAL_AS_OF_ENABLED)")
    provider: str = Field("", description="Override the agent's LLM provider; empty uses the deployment's default")
    language: str = Field("en", description="Response language")
    timezone: str = Field("UTC", description="Time zone")


# ============================================================
# Agent 实现
# ============================================================


class MirobodyTargetAgent(AbstractTargetAgent, name="mirobody", params_model=MirobodyTargetInfo):
    """自部署 mirobody 实例（HTTP + SSE）"""

    _display_meta = {
        "icon": (
            "M12 2.25c-5.385 0-9.75 4.365-9.75 9.75s4.365 9.75 9.75 9.75 9.75-4.365"
            " 9.75-9.75S17.385 2.25 12 2.25zm0 3a6.75 6.75 0 016.75 6.75A6.75 6.75 0"
            " 0112 18.75 6.75 6.75 0 015.25 12A6.75 6.75 0 0112 5.25zm0 3a3.75 3.75 0"
            " 100 7.5 3.75 3.75 0 000-7.5z"
        ),
        "color": "#0ea5e9",
        "features": ["Self-hosted", "mirobody", "SSE"],
    }
    _cost_meta = {
        # 部署侧自己调模型，账单不经本进程；实际用量从每轮的 `usage` 块读回，见 `cost`。
        "est_input_tokens": 0,
        "est_output_tokens": 0,
    }

    def __init__(self, target_config: MirobodyTargetInfo, history: list[BaseMessage] | None = None):
        super().__init__(target_config, history=history)
        self.config: MirobodyTargetInfo = target_config

        self.base_url = os.environ.get("MIROBODY_BASE_URL", "http://localhost:18080").rstrip("/")
        # 一轮是一次 `/api/chat`，部署侧在里面跑完整个 agent 循环，所以默认取框架
        # 统一口径（`AGENT_LLM_TIMEOUT`）而不是更小的字面量：同一道题在 300s 下得
        # 0.00、在 900s 下得 0.89，随评测方配置变化的数不是被测系统的属性。
        self.timeout = float(os.environ.get("MIROBODY_TIMEOUT") or get_agent_llm_timeout())
        # provider 属于"打哪个部署、用它哪个模型"这类基础设施参数，从 env 读，
        # 不写进题库 —— 题库不该锚定某个模型。config 里显式给的优先。
        self.provider = target_config.provider or os.environ.get("MIROBODY_PROVIDER", "")

        # 同一 case 内多轮共用一个 session，让部署侧的会话记忆生效。
        self.session_id = f"mirobody-eval-{uuid.uuid4().hex[:16]}"

        self._token: Optional[str] = None
        self._tools_used: list[str] = []

        # 部署每轮结束发一个 `usage` 块（LangChain usage_metadata 的字段：input_tokens 已含缓存读，
        # input_token_details.cache_read 单列）。逐轮累加进报告的 target 成本，键是部署报的模型名。
        self._cost = UsageMetadata(input_tokens=0, output_tokens=0, total_tokens=0)
        self.model = "mirobody"

        # 预加载历史（history 不经过对话循环，直接作为上下文回放）
        self._history_messages: list[dict[str, str]] = []
        for msg in self.history:
            if isinstance(msg, HumanMessage):
                self._history_messages.append({"role": "user", "content": str(msg.content)})
            elif isinstance(msg, AIMessage):
                self._history_messages.append({"role": "assistant", "content": str(msg.content)})

    # ---------------- 属性 ----------------

    @property
    def rate_limit_key(self) -> str | None:
        # 打的是自己的部署，不需要限速。
        return None

    @property
    def cost(self) -> UsageMetadata:
        return self._cost

    def get_session_info(self) -> SessionInfo:
        # has_user_data=True：被测部署确实持有该用户的健康档案（ingester 灌进去的），
        # 这正是这个 target 与 llm_api 之类基线的区别。
        return SessionInfo(user_id=self.config.user_email or "", user_token=self._token or "", has_user_data=True)

    # ---------------- 鉴权 ----------------

    async def _ensure_initialized(self) -> None:
        if self._token is not None:
            return
        if not self.config.user_email:
            raise RuntimeError(
                "未配置 user_email，无法确定要问哪个账号。题库需要在 "
                "`user.target_overrides.mirobody.user_email` 里带上它。"
            )
        async with MirobodyHTTP(self.base_url, timeout=60) as api:
            try:
                self._token = await api.login(self.config.user_email)
            except MirobodyHTTPError as e:
                raise RuntimeError(
                    f"登录 {self.config.user_email!r} 失败（{e}）。这个账号要先由该题库的 "
                    "ingester 创建并灌入数据，见 metadata.json 里的说明。"
                ) from e
        logger.info("[mirobody] %s @ %s", self.config.user_email, self.base_url)

    # ---------------- HTTP ----------------

    async def _call_chat(self, question: str) -> str:
        """POST /api/chat，按 SSE 累积 `text` 块。"""
        payload: dict[str, str] = {
            "question": question,
            "session_id": self.session_id,
            "language": self.config.language,
            "timezone": self.config.timezone,
        }
        if self.provider:
            payload["provider"] = self.provider
        if self.config.as_of:
            payload["as_of"] = self.config.as_of

        headers = {"Authorization": f"Bearer {self._token}", "Accept": "text/event-stream"}
        reply: list[str] = []
        asked = ""
        error = ""
        finish = None

        # 一个部署同一时刻只答一题（跨进程，见 mirobody_stack）：单进程部署里并发的题互相抢 CPU，
        # code_exec 的限时又把灌数据进沙箱的时间算在内，并发会把计算变成超时。超时从拿到名额起算。
        timeout = aiohttp.ClientTimeout(total=self.timeout)
        async with mirobody_stack.turn(self.base_url), aiohttp.ClientSession(timeout=timeout) as client:
            async with client.post(f"{self.base_url}/api/chat", json=payload, headers=headers) as resp:
                if resp.status != 200:
                    body = (await resp.text())[:400]
                    raise RuntimeError(f"/api/chat 返回 {resp.status}: {body}")
                # 请求被拒（未知字段、as_of 未开启、参数不合法）时部署回的是一个 JSON 信封而不是 SSE 流。
                if "text/event-stream" not in resp.headers.get("Content-Type", ""):
                    body = (await resp.text())[:400]
                    raise RuntimeError(f"/api/chat 拒绝了这一轮: {body}")

                async for raw in resp.content:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith(_SSE_PREFIX):
                        continue
                    try:
                        block = json.loads(line[len(_SSE_PREFIX) :].strip())
                    except json.JSONDecodeError:
                        continue
                    kind = block.get("type")
                    if kind == "text" and block.get("text"):
                        reply.append(str(block["text"]))
                    elif kind == "tool_call" and block.get("name"):
                        self._tools_used.append(str(block["name"]))
                    elif kind == "interrupt":
                        # 部署停下来反问用户（ask_user）。这是被测系统的回答方式，不是故障：
                        # 反问本身就是这一轮的回复，按它判分。
                        asked = str(((block.get("args") or {}).get("question")) or "")
                    elif kind == "error":
                        error = str(block.get("message") or block.get("error") or block)
                    elif kind == "usage":
                        self._add_usage(block)
                    elif kind == "end":
                        finish = block.get("finish_reason")
                        break

        text = "".join(reply) or asked
        if not text.strip():
            raise RuntimeError(f"mirobody 没有给出回答（finish_reason={finish!r}，error={error or '无'}）")
        if error:
            logger.warning("[mirobody] 回复中带错误块，仍采用已收到的文本: %s", error)
        return text

    def _add_usage(self, block: dict) -> None:
        """One turn's `usage` block into the case's running total."""
        from evaluator.utils.llm import accumulate_usage

        usage = UsageMetadata(
            input_tokens=int(block.get("input_tokens") or 0),
            output_tokens=int(block.get("output_tokens") or 0),
            total_tokens=int(block.get("total_tokens") or 0),
        )
        cache_read = int((block.get("input_token_details") or {}).get("cache_read") or 0)
        if cache_read:
            usage["input_token_details"] = {"cache_read": cache_read}
        self.model = str(block.get("model") or self.model)
        self._cost = accumulate_usage(self._cost, {self.model: usage})

    # ---------------- 主流程 ----------------

    async def _generate_next_reaction(self, test_action: Optional[TestAgentAction]) -> TargetAgentReaction:
        try:
            await self._ensure_initialized()

            if test_action is None:
                return TargetAgentReaction(
                    type="message",
                    message_list=[{"content": "Hello, I am your health assistant"}],
                )

            question = self._extract_user_input(test_action)
            if not question.strip():
                return TargetAgentReaction(type="message", message_list=[{"content": ""}])

            before = len(self._tools_used)
            text = await self._call_chat(question)
            # 只带本轮新增的工具调用，便于逐轮回看 agent 用了什么。
            turn_tools = self._tools_used[before:]

            return TargetAgentReaction(
                type="message",
                message_list=[{"content": text}],
                tool_calls=[{"name": name} for name in turn_tools] or None,
            )

        except Exception as e:
            logger.error("[mirobody] 调用失败: %s", e, exc_info=True)
            raise

    @staticmethod
    def _extract_user_input(test_action: TestAgentAction) -> str:
        if test_action.type == "semantic":
            return test_action.semantic_content or ""
        if test_action.type == "message":
            msg = test_action.message_content
            if isinstance(msg, dict):
                return msg.get("content", "")
            return ""
        return str(test_action.custom_content) if test_action.custom_content else ""

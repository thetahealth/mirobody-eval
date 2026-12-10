"""
MirobodyTargetAgent — the system under test is a self-hosted mirobody deployment

Registered name: "mirobody"

This is the other half of a line in the mirobody README: "we don't say 'trust us', we ship the
eval". Before it, none of this repository's targets was mirobody — there were base models and a
few RAG systems, but not mirobody itself, so a score here said something about ESL-Bench, not
about mirobody.

Flow:
1. Look up the user's numeric id in `health_app_user` by user_email
2. Sign an access token for that id with the deployment's own `JWT_KEY`
3. `POST {base_url}/api/chat` and accumulate the SSE chunks with `type=="reply"`
4. Record `queryTitle` (which tools the agent called) in session_info for review

**Why sign a token instead of logging in**: mirobody's login only accepts the emails in
`EMAIL_PREDEFINE_CODES` (when no SMTP is configured), and a seeded synthetic user
(`user5086@demo`) is not on that list — **there is no verification code to use**. Signing is
the only way in, not a shortcut. It needs the deployment's JWT_KEY, so the deployment's mirobody
must be importable — the same requirement seeding has (see `generator/eslbench/seed_mirobody.py`).

Prerequisites:
- `uv sync --extra mirobody --python 3.12` (the engine needs 3.12+; this project runs on 3.11,
  where the extra installs nothing), with the configuration pointing at the deployment under test
- The deployment's HTTP service is running (default http://localhost:18080)
- The user has been seeded: `python -m generator.eslbench.seed_mirobody --users user5086@demo`

Infrastructure parameters come from the environment, not the config:
- `MIROBODY_CONFIG`    Absolute path to the deployment's `config.{ENV}.yaml`. Without it the
                       engine searches the working directory — this repository, not the
                       deployment — and silently falls back to built-in defaults; the error then
                       names a database that does not exist
- `MIROBODY_BASE_URL`  Deployment address (default http://localhost:18080)
- `MIROBODY_TIMEOUT`   Seconds per turn. Unset, the framework-wide `AGENT_LLM_TIMEOUT` applies
                       (default 840) — one turn is one `/api/chat`, inside which the deployment
                       runs its whole agent loop (measured at 61 LLM calls / 567 s on a heavy
                       question), so this budget must be larger than a single call's, not smaller
- `MIROBODY_PROVIDER`  Override the agent's LLM provider. Empty uses the deployment's default,
                       chosen by which key is available (OPENROUTER → claude-sonnet,
                       DASHSCOPE → qwen), so a deployment with keys configured rarely needs it.
                       When the deployment cannot decrypt its own keys (`CONFIG_ENCRYPTION_KEY`
                       missing), it sends the ciphertext as the token and the agent reports an
                       upstream 401 rather than a configuration error
"""

import json
import logging
import os
import time
import uuid
from typing import Any, Literal, Optional

import aiohttp
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.messages.ai import UsageMetadata
from pydantic import BaseModel, ConfigDict, Field

from evaluator.core.interfaces.abstract_target_agent import AbstractTargetAgent
from evaluator.core.schema import SessionInfo, TargetAgentReaction, TestAgentAction
from evaluator.utils.config import get_agent_llm_timeout

logger = logging.getLogger(__name__)

# JWT 有效期：够跑完一整轮评测，又不至于签出一张长期有效的凭证。
_TOKEN_TTL_SECONDS = 6 * 60 * 60

# mirobody 的 chat 是 SSE，每个事件是 `data: {json}\n\n`。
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
                    "_comment": "Default — the DeepAgent of a local mirobody",
                    "type": "mirobody",
                    "agent": "Deep",
                    "user_email": "user5086@demo",
                },
            ],
        },
    )
    type: Literal["mirobody"] = Field(description="Target type")
    agent: Literal["Deep", "Mix", "Base"] = Field("Deep", description="mirobody agent type")
    user_email: Optional[str] = Field(None, description="Email of the user being asked about (must be seeded into the deployment)")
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
        # 部署侧自己调模型，token 成本不经本进程。
        "est_input_tokens": 0,
        "est_output_tokens": 0,
    }

    def __init__(self, target_config: MirobodyTargetInfo, history: list[BaseMessage] | None = None):
        super().__init__(target_config, history=history)
        self.config: MirobodyTargetInfo = target_config

        self.base_url = os.environ.get("MIROBODY_BASE_URL", "http://localhost:18080").rstrip("/")
        # 默认取框架统一口径（`AGENT_LLM_TIMEOUT`），而不是本模块自己的字面量。
        #
        # 上一版默认 300s，比框架给「单次 LLM 调用」的预算还小 —— 而这里一轮是
        # 一次 `/api/chat`，部署侧在里面自己跑完整个 agent 循环:跨全量统计的题
        # 实测 61 次 LLM 调用 + 41 次沙箱计算、耗时 567s。所以 300s 不是配得紧,
        # 是量级不对,后果是重题被判 0 分而不是被判错 —— 同一道题在 300s 下得
        # 0.00、在 900s 下得 0.89,一个随评测方配置变化的数不是被测系统的属性。
        #
        # `MIROBODY_TIMEOUT` 保留:它和 `AGENT_LLM_TIMEOUT` 是两个粒度(整轮 vs
        # 单次调用),不是重复的旋钮。
        self.timeout = float(os.environ.get("MIROBODY_TIMEOUT") or get_agent_llm_timeout())
        # provider 属于"打哪个部署、用它哪个模型"这类基础设施参数，从 env 读，
        # 不写进题库 —— 题库不该锚定某个模型。config 里显式给的优先。
        self.provider = target_config.provider or os.environ.get("MIROBODY_PROVIDER", "")

        # 同一 case 内多轮共用一个 session，让部署侧的会话记忆生效。
        self.session_id = f"holyeval-{uuid.uuid4().hex[:16]}"

        self._token: Optional[str] = None
        self._user_id: Optional[str] = None
        self._http: Optional[aiohttp.ClientSession] = None
        self._tools_used: list[str] = []

        self._cost = UsageMetadata(input_tokens=0, output_tokens=0, total_tokens=0)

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
        # has_user_data=True：被测部署确实持有该用户的健康档案（seed 灌进去的），
        # 这正是这个 target 与 llm_api 之类基线的区别。
        return SessionInfo(
            user_id=self._user_id or "",
            user_token=self._token or "",
            has_user_data=True,
        )

    # ---------------- 鉴权 ----------------

    @staticmethod
    async def _ensure_mirobody_config() -> None:
        """确保被测部署的 mirobody 配置已加载。

        本仓库的 runner 初始化的是自己的配置，不会碰 mirobody 的。而
        `execute_query` 和 JWT 签票都要读 mirobody 的配置（PG 连接、`JWT_KEY`），
        没初始化就是 `ValueError: no configuration found`。

        实现在 `evaluator.utils.mirobody_config`，与 seeder 共用一份 —— 这两处
        必须一致，而它们曾经不一致：seeder 调的是无参数的 `Config.init()`，于是
        README 里「先 seed 再评测」的流程，第一步就连到了一个谁也没配过的库
        （名字取自操作系统用户），而它后面那步评测却是好的。
        """
        from evaluator.utils.mirobody_config import ensure_mirobody_config

        await ensure_mirobody_config()

    async def _resolve_user_id(self, email: str) -> str:
        """邮箱 → `health_app_user.id`。查不到就报错，不静默当成"没有数据"。"""
        from mirobody.utils import execute_query

        rows = await execute_query(
            "SELECT id FROM health_app_user WHERE email = :email AND is_del = false",
            {"email": email},
        )
        if not rows:
            raise RuntimeError(
                f"该部署里没有用户 {email!r}。先 seed:\n"
                f"    python -m generator.eslbench.seed_mirobody --users {email}"
            )
        return str(rows[0]["id"])

    def _mint_token(self, user_id: str) -> str:
        """用部署的 JWT_KEY 给 *user_id* 签一张 access token。

        `mirobody/server/auth.py` 只从 `sub` 取用户 id（要求是正整数字符串），
        HS256 验签，校验 `exp`。所以最小可用 claim 就是 sub + exp。
        """
        import jwt
        from mirobody.utils.config import global_config

        key = global_config().get("JWT_KEY")
        if not key:
            raise RuntimeError(
                "该部署没有配 JWT_KEY，无法为合成用户签票。"
                "`deploy.sh` 生成的 config.{env}.yaml 里应当有这一项。"
            )

        now = int(time.time())
        return jwt.encode(
            {
                "sub": str(user_id),
                "iat": now,
                "exp": now + _TOKEN_TTL_SECONDS,
                "token_type": "oauth_access_token",
            },
            key,
            algorithm="HS256",
        )

    async def _ensure_initialized(self) -> None:
        if self._token is not None:
            return
        if not self.config.user_email:
            raise RuntimeError(
                "未配置 user_email，无法确定要问哪个用户。题库需要在 "
                "`user.target_overrides.mirobody.user_email` 里带上它。"
            )

        await self._ensure_mirobody_config()
        self._user_id = await self._resolve_user_id(self.config.user_email)
        self._token = self._mint_token(self._user_id)
        logger.info(
            "[mirobody] %s → user_id=%s @ %s",
            self.config.user_email,
            self._user_id,
            self.base_url,
        )

    # ---------------- HTTP ----------------

    async def _get_http(self) -> aiohttp.ClientSession:
        if self._http is None or self._http.closed:
            self._http = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=self.timeout))
        return self._http

    async def _close_http(self) -> None:
        if self._http and not self._http.closed:
            await self._http.close()
        self._http = None

    async def _call_chat(self, question: str) -> str:
        """POST /api/chat，按 SSE 累积回复文本。"""
        client = await self._get_http()

        payload: dict[str, Any] = {
            "question": question,
            "agent": self.config.agent,
            "session_id": self.session_id,
            "trace_id": uuid.uuid4().hex,
            "language": self.config.language,
            "timezone": self.config.timezone,
            "file_list": [],
        }
        if self.provider:
            payload["provider"] = self.provider

        headers = {
            "Authorization": f"Bearer {self._token}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }

        reply: list[str] = []
        error = ""

        async with client.post(f"{self.base_url}/api/chat", json=payload, headers=headers) as resp:
            if resp.status == 401:
                raise RuntimeError(
                    "/api/chat 返回 401 —— 签出的票被拒。通常是 eval 侧读到的 JWT_KEY "
                    "和被测部署实际在用的不是同一个（ENV / config.{env}.yaml 对不上）。"
                )
            if resp.status != 200:
                body = (await resp.text())[:400]
                raise RuntimeError(f"/api/chat 返回 {resp.status}: {body}")

            async for raw in resp.content:
                line = raw.decode("utf-8", "replace").strip()
                if not line or not line.startswith(_SSE_PREFIX):
                    continue
                try:
                    chunk = json.loads(line[len(_SSE_PREFIX):].strip())
                except json.JSONDecodeError:
                    continue

                kind = chunk.get("type")
                content = chunk.get("content")

                if kind == "reply" and content:
                    reply.append(str(content))
                elif kind == "queryTitle" and content:
                    self._tools_used.append(str(content))
                elif kind == "error":
                    error = str(content or "unknown error")
                elif kind == "end":
                    break

        if error and not reply:
            raise RuntimeError(f"mirobody agent 报错: {error}")
        if error:
            logger.warning("[mirobody] 回复中带错误分片，仍采用已收到的文本: %s", error)

        return "".join(reply)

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
            try:
                text = await self._call_chat(question)
            finally:
                # 框架没有 teardown 钩子，agent 对象被 runner 一直持有，所以每轮结束
                # 就关掉 HTTP 会话，否则批量跑分会攒下一堆 "Unclosed client session"。
                # 打的是本地部署，重建连接的代价可以忽略。
                await self._close_http()
            # 只带本轮新增的工具调用，便于逐轮回看 agent 用了什么。
            turn_tools = self._tools_used[before:]

            return TargetAgentReaction(
                type="message",
                message_list=[{"content": text}],
                tool_calls=[{"name": name} for name in turn_tools] or None,
            )

        except Exception as e:
            logger.error("[mirobody] 调用失败: %s", e, exc_info=True)
            await self._close_http()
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

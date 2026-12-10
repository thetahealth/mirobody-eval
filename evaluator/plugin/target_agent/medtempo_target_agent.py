"""
MedtempoTargetAgent — runs one MedTEMPO-Bench item the way its leaderboard did

Registered name: "medtempo"

MedTEMPO is not a chat benchmark. The model plays the admitting physician of a patient's k-th
stay: it gets age, sex and chief complaint, pages through the earlier stays with `recall` actions
(at most 8, inside a character budget) and submits a structured medication / problem /
diagnosis answer. That loop, its prompt (`llm-agent-v6`) and the `browse` memory the leaderboard
used are vendored verbatim in `evaluator/vendor/medtempo/` (tag eval-protocol-v2 of
medtempo-bench); this plugin only feeds them a model through `do_execute`.

Replaying the leaderboard's recorded model calls through the vendored loop reproduced 1,799 of
the 1,800 items of the nine LLM rows byte for byte; the one difference is a retry prompt that
quotes Python's JSON error message, which differs between Python versions.

The test agent's message is ignored: the item to run comes from the case (`item`). The reply is a
`custom` reaction holding the submission (or the failure), the recall queries and the call count.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Literal, Optional

from langchain_core.messages import BaseMessage
from langchain_core.messages.ai import UsageMetadata
from pydantic import BaseModel, ConfigDict, Field

from evaluator.core.interfaces.abstract_target_agent import AbstractTargetAgent
from evaluator.core.schema import TargetAgentReaction, TestAgentAction
from evaluator.utils.llm import BasicMessage, accumulate_usage, do_execute

logger = logging.getLogger(__name__)


class MedtempoTargetInfo(BaseModel):
    """One MedTEMPO item run by a model through the leaderboard's harness."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["medtempo"] = Field(description="Target type")
    model: str = Field(min_length=1, description="Model under test, e.g. openai/gpt-6.1-sol or deepseek:deepseek-flash")
    item: str = Field(default="", description="<subject_id>_<hadm_id> of the item (set per case)")
    bank: str = Field(default="synth_core200_v2n", description="Question bank directory under .data/")
    reasoning_effort: Optional[str] = Field(
        default="medium",
        description="Passed as the reasoning effort (the leaderboard default is medium; rows like '-high' used high)",
    )
    max_tokens: int = Field(default=32768, description="Per-call output limit (run.toml [agent])")


class _Gateway:
    """medtempo's `LLM` protocol over do_execute. The vendored agent is synchronous and runs in a
    worker thread; each call is handed back to the event loop that owns the async clients."""

    def __init__(self, loop: asyncio.AbstractEventLoop):
        self._loop = loop
        self.usage = UsageMetadata(input_tokens=0, output_tokens=0, total_tokens=0)
        self.calls = 0

    def complete(self, request):
        from evaluator.vendor.medtempo.llm import LLMError, LLMResponse

        system = next((m.content for m in request.messages if m.role == "system"), None)
        rest = [m for m in request.messages if m.role != "system"]
        history = [BasicMessage(role=m.role, content=m.content) for m in rest[:-1]]
        coro = do_execute(
            model=request.model,
            system_prompt=system,
            input=rest[-1].content,
            history_messages=history or None,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            thinking_level=request.reasoning_effort,
        )
        try:
            result = asyncio.run_coroutine_threadsafe(coro, self._loop).result()
        except Exception as e:   # the loop treats LLMError as an execution failure of the item
            raise LLMError(f"{type(e).__name__}: {e}") from e
        self.calls += 1
        self.usage = accumulate_usage(self.usage, result.usage)
        prompt = sum(u.get("input_tokens", 0) for u in result.usage.values())
        completion = sum(u.get("output_tokens", 0) for u in result.usage.values())
        return LLMResponse(result.content, prompt, completion, cached=False,
                           truncated=result.finish_reason == "length")


class MedtempoTargetAgent(AbstractTargetAgent, name="medtempo", params_model=MedtempoTargetInfo):
    """MedTEMPO-Bench item runner (browse memory, llm-agent-v6 prompt)"""

    _display_meta = {
        "icon": "M12 6v6h4.5m4.5 0a9 9 0 11-18 0 9 9 0 0118 0z",
        "color": "#0ea5e9",
        "features": ["Longitudinal", "Medication reconciliation", "Leaderboard harness"],
    }
    _cost_meta = {"est_input_tokens": 60000, "est_output_tokens": 6000}

    def __init__(self, target_config: MedtempoTargetInfo, history: list[BaseMessage] | None = None):
        super().__init__(target_config, history=history)
        self.config: MedtempoTargetInfo = target_config
        self.model = target_config.model
        self._cost = UsageMetadata(input_tokens=0, output_tokens=0, total_tokens=0)

    @property
    def cost(self) -> UsageMetadata:
        return self._cost

    async def _generate_next_reaction(self, test_action: Optional[TestAgentAction]) -> TargetAgentReaction:
        from evaluator.utils.medtempo_bank import load_item

        item = load_item(self.config.bank, self.config.item)
        gateway = _Gateway(asyncio.get_running_loop())
        outcome = await asyncio.to_thread(self._run, item, gateway)
        self._cost = accumulate_usage(self._cost, {self.model: gateway.usage})
        return TargetAgentReaction(type="custom", custom_content=outcome, usage={self.model: gateway.usage})

    def _run(self, item, gateway: _Gateway) -> dict[str, Any]:
        from evaluator.vendor.medtempo.baselines.browse import BrowseMemory
        from evaluator.vendor.medtempo.config import load_browse_config, load_run_config
        from evaluator.vendor.medtempo.harness.llm_agent import LlmAgent, LlmAgentError
        from evaluator.vendor.medtempo.harness.loop import RunError, run_unit
        from evaluator.vendor.medtempo.llm import LLMError

        agent = LlmAgent(gateway, model=self.model, max_tokens=self.config.max_tokens, temperature=0.0,
                         reasoning_effort=self.config.reasoning_effort, json_mode=False)
        recalls: list = []
        try:
            # count_tokens = len: the leaderboard's budget is in characters (run_arms.count_tokens)
            record = run_unit(agent=agent, memory=BrowseMemory(page_size=load_browse_config().page_size,
                                                               count_tokens=len),
                              units=item.unit.visible, presentation=item.presentation, as_of=item.unit.t_k,
                              run_config=load_run_config(), recalls=recalls)
        except (RunError, LLMError, LlmAgentError, ValueError) as exc:
            # A failed run is the model's result (no valid answer, truncation, filter), scored as such
            # by the medtempo evaluator; it is not replaced by an empty submission.
            return {"failed": True, "error": f"{type(exc).__name__}: {exc}",
                    "recall_queries": [r.query for r in recalls], "model_calls": gateway.calls}
        return {
            "failed": False,
            "submission": record.submission.to_obj(),
            "recall_queries": [r.query for r in record.recalls],
            "model_calls": gateway.calls,
        }

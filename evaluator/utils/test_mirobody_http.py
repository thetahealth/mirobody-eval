"""The mirobody HTTP client and the `mirobody` target against a fake deployment served in-process.

    pytest evaluator/utils/test_mirobody_http.py -v

The fake speaks the wire shapes of mirobody's `user_service.py` (password register/login),
`records_router.py` (`POST`/`GET /api/data`), `indicator_router.py` (`GET /api/v1/health-indicators`)
and the chat SSE blocks of `agent/wire/blocks.py`.
"""

from __future__ import annotations

import json

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from evaluator.core.schema import TestAgentAction
from evaluator.plugin.target_agent.mirobody_target_agent import MirobodyTargetAgent, MirobodyTargetInfo
from evaluator.utils import mirobody_http as mh


class Fake:
    """One deployment: accounts, readings, and a scripted chat stream."""

    def __init__(self) -> None:
        self.accounts: dict[str, str] = {}
        self.rows: dict[str, list[dict]] = {}
        self.chats: list[dict] = []
        self.batches: list[int] = []
        self.refuse: set[str] = set()  # indicator names written as out-of-range
        self.chat_blocks: list[dict] = []
        self.chat_json: dict | None = None
        self.hide = 0  # rows the read-back leaves out, as a store that lost them would

    def user(self, request: web.Request) -> str:
        token = request.headers.get("Authorization", "").removeprefix("Bearer ")
        return next(e for e, t in self.accounts.items() if t == token)

    async def register(self, request: web.Request) -> web.Response:
        body = await request.json()
        if body["email"] in self.accounts:
            return web.json_response({"code": -4, "msg": "exists"})
        self.accounts[body["email"]] = f"tok-{len(self.accounts)}"
        return web.json_response({"code": 0, "data": {"access_token": self.accounts[body["email"]]}})

    async def login(self, request: web.Request) -> web.Response:
        body = await request.json()
        if body["email"] not in self.accounts or body["password"] != mh.ACCOUNT_PASSWORD:
            return web.json_response({"code": -1, "msg": "Invalid email or password."})
        return web.json_response({"code": 0, "data": {"access_token": self.accounts[body["email"]]}})

    async def write(self, request: web.Request) -> web.Response:
        recs = (await request.json())["records"]
        assert len(recs) <= mh.MAX_RECORDS
        self.batches.append(len(recs))
        mine = self.rows.setdefault(self.user(request), [])
        kept = [r for r in recs if r["indicator"] not in self.refuse]
        ingested = 0
        for r in kept:
            t = r["time"] if "T" in r["time"] else r["time"] + "T00:00:00"
            row = {"indicator": r["indicator"], "value": str(r["value"]), "time": t + "+00:00"}
            if row not in mine:  # a reading already held is a retry, not a second row
                mine.append(row)
                ingested += 1
        rejected = {"out-of-range": len(recs) - len(kept)} if len(kept) < len(recs) else {}
        return web.json_response({"status": "ok", "ingested": ingested, "standardized": 0, "rejected": rejected})

    async def read(self, request: web.Request) -> web.Response:
        mine = self.rows.get(self.user(request), [])
        mine = mine[: len(mine) - self.hide]
        limit, offset = int(request.query["limit"]), int(request.query["offset"])
        page = mine[offset : offset + limit]
        return web.json_response({"object": "list", "data": page, "has_more": offset + limit < len(mine)})

    async def indicators(self, request: web.Request) -> web.Response:
        mine = self.rows.get(self.user(request), [])
        kw = request.query["keywords"].lower()
        names = sorted({r["indicator"] for r in mine if kw in r["indicator"].lower()})
        rows = [{"indicator": n, "count": sum(r["indicator"] == n for r in mine)} for n in names]
        return web.json_response({"code": 0, "msg": "ok", "data": {"rows": rows}})

    async def chat(self, request: web.Request) -> web.StreamResponse:
        body = await request.json()
        self.chats.append({"user": self.user(request), **body})
        if self.chat_json is not None:
            return web.json_response(self.chat_json)
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        for block in self.chat_blocks:
            await resp.write(f"data: {json.dumps(block)}\n\n".encode())
        return resp

    def app(self) -> web.Application:
        app = web.Application()
        app.router.add_post("/password/register", self.register)
        app.router.add_post("/password/login", self.login)
        app.router.add_post("/api/data", self.write)
        app.router.add_get("/api/data", self.read)
        app.router.add_get("/api/v1/health-indicators", self.indicators)
        app.router.add_post("/api/chat", self.chat)
        return app


@pytest.fixture
async def deployment():
    fake = Fake()
    server = TestServer(fake.app())
    await server.start_server()
    yield fake, str(server.make_url("")).rstrip("/")
    await server.close()


def _recs(n: int) -> list[dict]:
    return [{"indicator": "Steps", "value": f"{1000 + i}.5", "time": f"2024-01-{1 + i % 28:02d}"} for i in range(n)]


async def test_put_writes_in_batches_and_finds_everything_held(deployment):
    fake, url = deployment
    async with mh.MirobodyHTTP(url) as api:
        held = await mh.put(api, "a@x.test", _recs(1200) + [{"indicator": "Sex", "value": "f", "time": "2024-01-01"}])
    assert fake.batches == [500, 500, 201]
    assert held.ok, held.summary()
    assert held.written == 1201


async def test_put_again_is_still_held(deployment):
    fake, url = deployment
    async with mh.MirobodyHTTP(url) as api:
        await mh.put(api, "a@x.test", _recs(3))
        held = await mh.put(api, "a@x.test", _recs(3))
    assert held.ok, held.summary()


async def test_a_reading_the_deployment_refused_is_reported_and_the_rest_still_checked(deployment):
    fake, url = deployment
    fake.refuse = {"Steps"}
    async with mh.MirobodyHTTP(url) as api:
        held = await mh.put(api, "a@x.test", _recs(2) + [{"indicator": "Age", "value": "40", "time": "2024-01-01"}])
    assert held.ok, held.summary()
    assert held.rejected == {"out-of-range": 2} and len(held.refused) == 2
    assert held.not_found == []  # nothing held under that name, so nothing to find
    assert "refused 2" in held.summary()


async def test_a_reading_missing_without_a_refusal_fails_the_check(deployment):
    fake, url = deployment
    async with mh.MirobodyHTTP(url) as api:
        fake.hide = 1  # lost, and nobody said so
        held = await mh.put(api, "a@x.test", _recs(3))
    assert not held.ok and held.refused == [] and len(held.missing) == 1


_LAST: dict = {}


async def _ask(url: str, monkeypatch, **cfg) -> tuple[str, list]:
    monkeypatch.setenv("MIROBODY_BASE_URL", url)
    agent = MirobodyTargetAgent(MirobodyTargetInfo(type="mirobody", **cfg))
    _LAST["agent"] = agent
    reaction = await agent._generate_next_reaction(TestAgentAction(type="semantic", semantic_content="How many steps?"))
    return reaction.message_list[0]["content"], reaction.tool_calls


async def test_target_logs_in_sends_as_of_and_reads_text_and_tool_calls(deployment, monkeypatch):
    fake, url = deployment
    fake.accounts["u@x.test"] = "tok-u"
    fake.chat_blocks = [
        {"type": "start", "id": "m1"},
        {"type": "tool_call", "id": "c1", "name": "query_health_indicators", "args": {}},
        {"type": "text", "text": "You walked 8,859 steps.\n"},
        {"type": "text", "text": "ANSWER: 8859"},
        {"type": "usage", "model": "arm-chat", "input_tokens": 1200, "output_tokens": 80, "total_tokens": 1280,
         "input_token_details": {"cache_read": 1000}},
        {"type": "end", "finish_reason": "stop"},
    ]
    text, tools = await _ask(url, monkeypatch, user_email="u@x.test", as_of="2024-05-16")
    assert text == "You walked 8,859 steps.\nANSWER: 8859"
    assert tools == [{"name": "query_health_indicators"}]
    sent = fake.chats[0]
    assert sent["user"] == "u@x.test" and sent["as_of"] == "2024-05-16" and sent["question"] == "How many steps?"
    assert "agent" not in sent  # the deployment refuses unknown fields
    agent = _LAST["agent"]
    assert agent.model == "arm-chat"
    assert agent.cost["input_tokens"] == 1200 and agent.cost["output_tokens"] == 80
    assert agent.cost["input_token_details"]["cache_read"] == 1000


async def test_target_reports_a_refused_turn(deployment, monkeypatch):
    fake, url = deployment
    fake.accounts["u@x.test"] = "tok-u"
    fake.chat_json = {"code": -5, "msg": "as_of is not enabled on this server (EVAL_AS_OF_ENABLED is off)."}
    with pytest.raises(RuntimeError, match="EVAL_AS_OF_ENABLED"):
        await _ask(url, monkeypatch, user_email="u@x.test", as_of="2024-05-16")


async def test_target_takes_a_clarifying_question_as_the_reply(deployment, monkeypatch):
    fake, url = deployment
    fake.accounts["u@x.test"] = "tok-u"
    fake.chat_blocks = [
        {"type": "interrupt", "name": "ask_user", "args": {"question": "Which day do you mean?"}},
        {"type": "end", "finish_reason": "interrupt"},
    ]
    text, _ = await _ask(url, monkeypatch, user_email="u@x.test")
    assert text == "Which day do you mean?"


async def test_target_without_the_account_says_to_ingest_first(deployment, monkeypatch):
    _, url = deployment
    with pytest.raises(RuntimeError, match="ingester"):
        await _ask(url, monkeypatch, user_email="nobody@x.test")

"""A mirobody deployment's own HTTP API: accounts, records, and the catalogue the agent reads.

Everything mirobody-eval puts into a deployment, and every account it asks questions as, goes
through the endpoints the deployment publishes for exactly that:

* ``POST /password/register`` and ``/password/login``: one account per synthetic user. A
  deployment without mail configured registers an address without a code, which is what a
  self-hosted evaluation stack is.
* ``POST /api/data``: readings, at most :data:`MAX_RECORDS` per request. Every write is
  standardized on the way in (name to LOINC where the resolver knows it, unit to UCUM), out of
  range values are refused per row, and re-sending a batch writes nothing twice.
* ``GET /api/data``: the readings back, as written, for checking a write.
* ``GET /api/v1/health-indicators``: the same read authority the agent's
  ``query_health_indicators`` tool uses, so "the agent can find it" is checked against what the
  agent would get, not against a table.

No database connection and no import of the engine: what is tested is the deployment as anyone
can reach it.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import aiohttp

#: `POST /api/data` takes at most this many records per request (`records_router.py`).
MAX_RECORDS = 500

#: The password of every synthetic account this repository creates. The accounts hold synthetic
#: or published benchmark data on a deployment you run, and the ingester and the target agent
#: both need to know it; it protects nothing.
ACCOUNT_PASSWORD = "mirobody-eval-synthetic"

#: Rows per page when reading records back (`GET /api/data` caps `limit` at 1000).
_PAGE = 1000


class MirobodyHTTPError(RuntimeError):
    """The deployment answered, and the answer was a refusal."""


@dataclass
class WriteReport:
    """What `POST /api/data` said about a set of records, summed over its requests."""

    sent: int = 0
    ingested: int = 0
    standardized: int = 0
    rejected: Counter = field(default_factory=Counter)

    def add(self, sent: int, reply: dict[str, Any]) -> None:
        self.sent += sent
        self.ingested += int(reply.get("ingested") or 0)
        self.standardized += int(reply.get("standardized") or 0)
        self.rejected.update({k: int(v) for k, v in (reply.get("rejected") or {}).items()})


def _envelope_data(payload: Any, what: str) -> Any:
    """The `data` of a house envelope (`{code, msg, data}`), or an error naming *what*."""
    if not isinstance(payload, dict) or payload.get("code") not in (0, 200):
        raise MirobodyHTTPError(f"{what}: {str(payload)[:300]}")
    return payload.get("data")


class MirobodyHTTP:
    """One deployment, reached over HTTP. Use as an async context manager."""

    def __init__(self, base_url: str, *, timeout: float = 600.0):
        self.base_url = base_url.rstrip("/")
        self._timeout = aiohttp.ClientTimeout(total=timeout)
        self._http: aiohttp.ClientSession | None = None

    async def __aenter__(self) -> MirobodyHTTP:
        self._http = aiohttp.ClientSession(timeout=self._timeout)
        return self

    async def __aexit__(self, *exc: object) -> None:
        if self._http is not None:
            await self._http.close()
        self._http = None

    @property
    def http(self) -> aiohttp.ClientSession:
        if self._http is None:
            raise RuntimeError("MirobodyHTTP is used outside `async with`")
        return self._http

    async def _json(self, method: str, path: str, *, token: str | None = None, **kw: Any) -> Any:
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        async with self.http.request(method, self.base_url + path, headers=headers, **kw) as resp:
            body = await resp.json(content_type=None)
            if resp.status != 200:
                raise MirobodyHTTPError(f"{method} {path} -> {resp.status}: {str(body)[:300]}")
            return body

    # ---------------- accounts ----------------

    async def login(self, email: str) -> str:
        """An access token for *email*, which must already exist with :data:`ACCOUNT_PASSWORD`."""
        body = await self._json("POST", "/password/login", json={"email": email, "password": ACCOUNT_PASSWORD})
        token = ((body or {}).get("data") or {}).get("access_token") if isinstance(body, dict) else None
        if not token:
            raise MirobodyHTTPError(f"login {email}: {str(body)[:300]}")
        return token

    async def account(self, email: str) -> str:
        """Create *email* if it does not exist, and return a token for it."""
        body = await self._json("POST", "/password/register", json={"email": email, "password": ACCOUNT_PASSWORD})
        token = ((body or {}).get("data") or {}).get("access_token") if isinstance(body, dict) else None
        return token or await self.login(email)

    # ---------------- records ----------------

    async def write(self, token: str, records: list[dict[str, Any]]) -> WriteReport:
        """`POST /api/data` in batches of :data:`MAX_RECORDS`, every reply summed."""
        report = WriteReport()
        for i in range(0, len(records), MAX_RECORDS):
            batch = records[i : i + MAX_RECORDS]
            reply = await self._json("POST", "/api/data", token=token, json={"records": batch})
            if not isinstance(reply, dict) or reply.get("status") != "ok":
                raise MirobodyHTTPError(f"POST /api/data: {str(reply)[:300]}")
            report.add(len(batch), reply)
        return report

    async def records(self, token: str) -> list[dict[str, Any]]:
        """Every reading of the account, as `GET /api/data` returns them."""
        rows: list[dict[str, Any]] = []
        while True:
            page = await self._json("GET", "/api/data", token=token, params={"limit": _PAGE, "offset": len(rows)})
            rows.extend(page.get("data") or [])
            if not page.get("has_more"):
                return rows

    async def find(self, token: str, keyword: str) -> list[dict[str, Any]]:
        """What the agent's catalogue lookup returns for one keyword (`view=stats`, whole record)."""
        body = await self._json(
            "GET", "/api/v1/health-indicators", token=token, params={"keywords": keyword, "view": "stats"}
        )
        return (_envelope_data(body, f"health-indicators {keyword!r}") or {}).get("rows") or []


# ---------------- putting one account's data in, and proving it is there ----------------


@dataclass
class Holding:
    """What the deployment holds for one account, against what was written to it."""

    email: str
    written: int
    rejected: Counter
    #: Written and not held. When their number is what the deployment said it refused, these
    #: are the refused readings: its own range check, part of the system under test.
    missing: list[tuple]
    unexpected: list[tuple]
    not_found: list[str]

    @property
    def refused(self) -> list[tuple]:
        """The readings the deployment refused, when the read-back accounts for exactly those."""
        return self.missing if len(self.missing) == sum(self.rejected.values()) else []

    @property
    def ok(self) -> bool:
        return len(self.missing) == sum(self.rejected.values()) and not (self.unexpected or self.not_found)

    def summary(self) -> str:
        if self.ok:
            text = f"{self.email}: {self.written - len(self.refused)} readings held and findable"
            if self.refused:
                text += f"; the deployment refused {len(self.refused)} {dict(self.rejected)}: {self.refused[:3]}"
            return text
        return (
            f"{self.email}: {self.written} written; refused {dict(self.rejected)}; "
            f"{len(self.missing)} not held (e.g. {self.missing[:2]}); "
            f"{len(self.unexpected)} held but not written (e.g. {self.unexpected[:2]}); "
            f"not found by name: {self.not_found[:5]}"
        )


def _instant(time: str) -> str:
    """A written or read-back time as one UTC instant (`2023-10-01` and `2023-10-01T00:00:00+00:00` agree)."""
    parsed = datetime.fromisoformat(time.replace("Z", "+00:00"))
    return (parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)).astimezone(UTC).isoformat()


def _key(name: str, value: Any, time: str) -> tuple[str, str, str]:
    return name, str(value), _instant(time)


async def put(api: MirobodyHTTP, email: str, records: list[dict[str, Any]]) -> Holding:
    """Create *email*, write *records* to it, and check the deployment holds them.

    Held means three things. Reading the account back returns exactly the readings written,
    each name, value and time, no more, and fewer only by the readings the deployment said it
    refused (its range check: a reading it judges implausible is not stored, which is its
    behaviour to be measured, not a fault in the write). A second run writes nothing, so this
    holds on a re-run too. And the catalogue lookup behind the agent's `query_health_indicators`,
    asked for each indicator by the name it was written under, returns a series with as many
    readings as the account holds under that name.
    """
    token = await api.account(email)
    report = await api.write(token, records)

    held = [_key(r["indicator"], r["value"], r["time"] or "") for r in await api.records(token)]
    want = Counter(_key(r["indicator"], r["value"], r["time"]) for r in records)
    got = Counter(held)

    per_name = Counter(name for name, _, _ in held)
    not_found = []
    for name in sorted({r["indicator"] for r in records}):
        n = per_name[name]
        if n and not any(row.get("count") == n for row in await api.find(token, name)):
            not_found.append(name)

    return Holding(
        email=email,
        written=len(records),
        rejected=report.rejected,
        missing=sorted((want - got).elements()),
        unexpected=sorted((got - want).elements()),
        not_found=not_found,
    )

"""Put the data of a WearableQA `ingested-*` dataset's questions into a mirobody deployment.

    uv run python -m generator.wearableqa.ingest_mirobody --dataset ingested-sample160-20260903 \\
        --base-url http://localhost:18080

The `ingested-*` datasets ask the same questions as the baseline ones with the data taken out of
the prompt: the profile, the daily wearable metrics and the blood panel are in the deployment,
and the agent has to find them with its own tools. Which readings a question's account holds,
and under which names, is `generator.wearableqa.mirobody_records`.

One account per distinct set of readings, not per user: a user's questions end on different
days and hide different metrics, and an account shared across them would show a question data
from after its own last day, or a metric its prompt withholds. Questions whose prompts show the
same data share one account (the 160 of the sample need 147 accounts; the full 4,084, 3,358).

Each account is written through `POST /api/data`, read back, and checked: nothing refused,
exactly the readings written, every indicator found by its name through the catalogue lookup
the agent's `query_health_indicators` uses. The script exits non-zero if any account fails.
Run it again at any time: the deployment ignores a reading it already holds.

Size: the sample's 147 accounts hold 639,082 readings, about 1,300 requests of 500.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from collections import defaultdict

from evaluator.utils import mirobody_stack
from evaluator.utils.mirobody_http import Holding, MirobodyHTTP, MirobodyHTTPError, put

from .mirobody_records import account, readings
from .prepare_data import BATCH, INGESTED_FULL, INGESTED_SAMPLE, bank_dir, read_both


def accounts(dataset: str) -> dict[str, list[dict]]:
    """Account → readings, for every question of *dataset*."""
    ids = {json.loads(line)["id"] for line in (bank_dir() / f"{dataset}.jsonl").open(encoding="utf-8")}
    out: dict[str, list[dict]] = {}
    for row, structured in read_both():
        if row["id"] in ids:
            recs = readings(row, structured)
            out[account(recs, BATCH)] = recs
    return out


async def run(base_url: str, dataset: str, concurrency: int) -> list[Holding]:
    todo = accounts(dataset)
    total = sum(len(r) for r in todo.values())
    print(f"[wearableqa] {dataset}: {len(todo)} accounts, {total} readings -> {base_url}")
    sem = asyncio.Semaphore(concurrency)
    held: list[Holding] = []
    tally: dict[bool, int] = defaultdict(int)

    async def one(api: MirobodyHTTP, email: str, recs: list[dict]) -> None:
        async with sem:
            holding = await put(api, email, recs)
        held.append(holding)
        tally[holding.ok] += 1
        if not holding.ok or holding.refused:
            print(f"[wearableqa] {holding.summary()}")
        if len(held) % 10 == 0 or len(held) == len(todo):
            print(f"[wearableqa] {len(held)}/{len(todo)} accounts done, {tally[False]} not held as written")

    async with mirobody_stack.exclusive(base_url), MirobodyHTTP(base_url) as api:
        await asyncio.gather(*(one(api, email, recs) for email, recs in todo.items()))
    return held


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=[INGESTED_SAMPLE, INGESTED_FULL])
    ap.add_argument(
        "--base-url",
        default=os.environ.get("MIROBODY_BASE_URL", "http://localhost:18080"),
        help="the deployment (default: $MIROBODY_BASE_URL, else http://localhost:18080)",
    )
    ap.add_argument("--concurrency", type=int, default=4, help="accounts written at once (default 4)")
    args = ap.parse_args()
    if not (bank_dir() / f"{args.dataset}.jsonl").is_file():
        raise SystemExit(f"[wearableqa] no bank for {args.dataset}: run python -m generator.wearableqa.prepare_data first")
    try:
        held = asyncio.run(run(args.base_url, args.dataset, args.concurrency))
    except MirobodyHTTPError as e:
        raise SystemExit(f"[wearableqa] the deployment refused: {e}") from e
    bad = [h for h in held if not h.ok]
    if bad:
        raise SystemExit(f"[wearableqa] {len(bad)} of {len(held)} accounts do not hold what was written; see above")
    print(f"[wearableqa] {len(held)} accounts ready on {args.base_url}")


if __name__ == "__main__":
    main()

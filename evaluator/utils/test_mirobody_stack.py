"""mirobody_stack: one question at a time per deployment, across processes. No network.

    pytest evaluator/utils/test_mirobody_stack.py -v
"""

from __future__ import annotations

import asyncio
import subprocess
import sys
import textwrap

import pytest

from evaluator.utils import mirobody_stack

URL = "http://127.0.0.1:19160"


@pytest.fixture(autouse=True)
def _locks(tmp_path, monkeypatch):
    monkeypatch.setenv("MIROBODY_STACK_LOCK_DIR", str(tmp_path))
    monkeypatch.setattr(mirobody_stack, "POLL_S", 0.01)
    monkeypatch.delenv("MIROBODY_STACK_SLOTS", raising=False)


async def _overlap(n_slots: int, url_b: str = URL) -> int:
    """How many turns were in flight at once, at most, for four turns started together."""
    live = peak = 0

    async def one(url: str) -> None:
        nonlocal live, peak
        async with mirobody_stack.turn(url):
            live += 1
            peak = max(peak, live)
            await asyncio.sleep(0.05)
            live -= 1

    await asyncio.gather(one(URL), one(url_b), one(URL), one(url_b))
    return peak


def test_one_turn_at_a_time_by_default():
    assert asyncio.run(_overlap(1)) == 1


def test_slots_raise_the_limit(monkeypatch):
    monkeypatch.setenv("MIROBODY_STACK_SLOTS", "2")
    assert asyncio.run(_overlap(2)) == 2


def test_other_deployments_are_not_held_up():
    assert asyncio.run(_overlap(1, url_b="http://127.0.0.1:19170")) == 2


def test_exclusive_never_overlaps_a_turn(monkeypatch):
    monkeypatch.setenv("MIROBODY_STACK_SLOTS", "2")
    spans: dict[str, list[tuple[float, float]]] = {"turn": [], "write": []}

    async def main() -> None:
        loop = asyncio.get_running_loop()

        async def held(kind: str, delay: float) -> None:
            await asyncio.sleep(delay)
            cm = mirobody_stack.exclusive(URL) if kind == "write" else mirobody_stack.turn(URL)
            async with cm:
                t0 = loop.time()
                await asyncio.sleep(0.03)
                spans[kind].append((t0, loop.time()))

        await asyncio.gather(held("turn", 0), held("turn", 0), held("write", 0.01), held("turn", 0.02))

    asyncio.run(main())
    (w0, w1), = spans["write"]
    assert len(spans["turn"]) == 3
    assert all(t1 <= w0 or t0 >= w1 for t0, t1 in spans["turn"])


def test_a_slot_held_by_another_process_blocks_this_one(tmp_path):
    held = subprocess.Popen(
        [sys.executable, "-c", textwrap.dedent(f"""
            import asyncio, os, sys, time
            os.environ["MIROBODY_STACK_LOCK_DIR"] = {str(tmp_path)!r}
            from evaluator.utils import mirobody_stack
            async def main():
                async with mirobody_stack.turn({URL!r}):
                    print("held", flush=True)
                    time.sleep(0.5)
            asyncio.run(main())
        """)],
        stdout=subprocess.PIPE, text=True,
    )
    assert held.stdout.readline().strip() == "held"

    async def wait() -> float:
        loop = asyncio.get_running_loop()
        t0 = loop.time()
        async with mirobody_stack.turn(URL):
            return loop.time() - t0

    assert asyncio.run(wait()) > 0.2
    held.wait()

"""One question at a time per mirobody deployment, across every run on this machine.

A self-hosted deployment answers `/api/chat` in one server process: every question in flight
shares its CPU, and its `code_exec` tool counts the time spent parsing a turn's data into the
sandbox against the calculation's own 15-30 s limit. Questions asked side by side therefore slow
each other down and turn calculations into timeouts, which then score as the deployment's
failures. Measured on 16 WearableQA questions with Apodex H1 (2026-12-18): asked four at a time,
60 of 63 `code_exec` calls timed out; asked one at a time, 0 of 30.

:func:`turn` holds one of the deployment's slots for one `/api/chat` turn; :func:`exclusive`
holds all of them, for writing data into it. A slot is an exclusive `flock` on a file named
after the deployment's address, so the limit holds across processes — two runs started from two
shells, a run and the Web UI, a run and an ingest — as long as they run on the same machine.
`MIROBODY_STACK_SLOTS` (default 1) sets how many questions one deployment takes at once. The
time spent waiting for a slot is not part of a turn's timeout: the turn starts when it has one.
"""

from __future__ import annotations

import asyncio
import fcntl
import logging
import os
import re
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator, BinaryIO

logger = logging.getLogger(__name__)

#: Seconds between attempts while every slot is taken.
POLL_S = 0.5


def slots() -> int:
    return max(1, int(os.environ.get("MIROBODY_STACK_SLOTS") or 1))


def lock_dir() -> Path:
    return Path(os.environ.get("MIROBODY_STACK_LOCK_DIR") or Path(tempfile.gettempdir()) / "mirobody-eval-stacks")


def _files(base_url: str, n: int) -> list[Path]:
    key = re.sub(r"[^A-Za-z0-9.]+", "_", base_url.split("://", 1)[-1].rstrip("/"))
    d = lock_dir()
    d.mkdir(parents=True, exist_ok=True)
    return [d / f"{key}.{i}.lock" for i in range(n)]


def _try(path: Path) -> BinaryIO | None:
    f = path.open("ab")
    try:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.close()
        return None
    return f


def _release(held: list[BinaryIO]) -> None:
    for f in held:
        fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        f.close()


@asynccontextmanager
async def turn(base_url: str) -> AsyncIterator[None]:
    """Hold one of *base_url*'s slots while the block runs."""
    paths = _files(base_url, slots())
    waited = False
    while True:
        for p in paths:
            f = _try(p)
            if f is not None:
                try:
                    yield
                finally:
                    _release([f])
                return
        if not waited:
            logger.info("[mirobody] %s is answering another question; waiting for it", base_url)
            waited = True
        await asyncio.sleep(POLL_S)


@asynccontextmanager
async def exclusive(base_url: str) -> AsyncIterator[None]:
    """Hold every slot of *base_url*: no question is asked while the block runs."""
    held: list[BinaryIO] = []
    told = False
    try:
        for p in _files(base_url, slots()):
            while (f := _try(p)) is None:
                if not told:
                    print(f"[mirobody] waiting for the questions in flight on {base_url} to finish", flush=True)
                    told = True
                await asyncio.sleep(POLL_S)
            held.append(f)
        yield
    finally:
        _release(held)

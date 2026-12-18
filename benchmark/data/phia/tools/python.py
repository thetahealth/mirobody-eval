"""PHIA's code tier: one tool that runs Python over the user's two tables.

    tool_group: "phia/python", tool_context: {"user": 41}

The paper (Merrill et al., arXiv:2406.06464) compares answering from the data written as text with
answering by writing pandas code over the user's daily summary and workout log. The `code-*-v2`
datasets are that second setting for a bare model: the prompt gives the profile, "today" and the
columns, and the rows are only here, as the pandas DataFrames `summary` and `exercise`.

Each call runs in a fresh `python -I` subprocess, in an empty temporary directory, with an empty
environment (no API keys), a CPU-time limit and a wall-clock timeout. That keeps a model's code
from reading this process's secrets or state; it is not a security boundary against code written
to escape, so run it only on a machine where model-written Python may run.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from langchain_core.tools import BaseTool, StructuredTool

from generator.phia.prepare_data import PROFILE_COLUMNS, source_dir

#: Seconds of wall clock and of CPU one call may take, and characters of output returned.
TIMEOUT_S = 60
MAX_OUTPUT = 20_000

#: Loads both tables and runs the model's code as a cell: the last expression's value is printed.
_RUNNER = """
import ast, json, sys
import pandas as pd
paths = json.loads(sys.argv[1])
summary = pd.read_csv(paths["summary"], parse_dates=["datetime", "bed_time", "wake_up_time"])
summary = summary.drop(columns=[c for c in paths["drop"] if c in summary.columns])
exercise = pd.read_csv(paths["exercise"], parse_dates=["date", "startTime", "endTime"])
exercise = exercise.drop(columns=["pseudo_id2"])
tree = ast.parse(sys.stdin.read())
last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
scope = {"pd": pd, "summary": summary, "exercise": exercise}
exec(compile(tree, "<code>", "exec"), scope)
if last is not None:
    value = eval(compile(ast.Expression(last.value), "<code>", "eval"), scope)
    if value is not None:
        print(value)
"""


def _limit_cpu() -> None:  # pragma: no cover — runs in the child
    import resource

    resource.setrlimit(resource.RLIMIT_CPU, (TIMEOUT_S, TIMEOUT_S))


def run_python(code: str, user: int) -> str:
    """Run *code* with `summary` and `exercise` loaded for *user*; stdout, then stderr if any."""
    src = source_dir() / "synthetic_wearable_users"
    paths = {
        "summary": str(src / f"summary_df_{user}.csv"),
        "exercise": str(src / f"exercise_df_{user}.csv"),
        "drop": ["pseudo_id2", *PROFILE_COLUMNS],
    }
    with tempfile.TemporaryDirectory() as cwd:
        try:
            done = subprocess.run(  # noqa: S603 — fixed interpreter and runner, code on stdin
                [sys.executable, "-I", "-c", _RUNNER, json.dumps(paths)],
                input=code, capture_output=True, text=True, cwd=cwd, env={}, timeout=TIMEOUT_S,
                preexec_fn=_limit_cpu,
            )
        except subprocess.TimeoutExpired:
            return f"error: the code ran past {TIMEOUT_S} seconds and was stopped"
    out = done.stdout
    err = done.stderr.strip()
    if err:
        # The traceback's last line names the error; the frames above it are the runner's.
        out += ("\n" if out else "") + err.splitlines()[-1]
    elif done.returncode != 0:
        out += f"\nerror: exit code {done.returncode}"
    if len(out) > MAX_OUTPUT:
        out = out[:MAX_OUTPUT] + f"\n[output cut at {MAX_OUTPUT} characters]"
    return out or "(no output: print what you need, or end with an expression)"


def get_tools(user: int, **_: object) -> list[BaseTool]:
    """The tool, bound to one PHIA user's tables."""
    if not (source_dir() / "synthetic_wearable_users" / f"summary_df_{user}.csv").is_file():
        raise FileNotFoundError(f"PHIA user {user}: run python -m generator.phia.prepare_data first")

    def _run(code: str) -> str:
        return run_python(code, user)

    return [
        StructuredTool.from_function(
            func=_run,
            name="run_python",
            description=(
                "Run Python 3 with pandas. `summary` (one row per day) and `exercise` (one row per "
                "workout) are pandas DataFrames of this person's data; datetime, bed_time, "
                "wake_up_time, date, startTime and endTime are parsed as datetimes. Output is what "
                "the code prints, then the value of the last expression. Each call starts fresh: "
                "variables do not carry over. No network or files."
            ),
        )
    ]


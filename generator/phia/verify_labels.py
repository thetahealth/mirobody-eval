"""Re-derive `verified_rows.json`: which PHIA answers the released data and code reproduce.

    uv run python -m generator.phia.prepare_data        # fetch the pinned files first
    PYTHONPATH=. uv run --no-project --with "pandas>=2.2,<3" --with numpy \
        python -m generator.phia.verify_labels          # per-user counts; --write updates the list

The reference code was written against pandas 2. Under pandas 3 the same code returns different
values for a few dozen questions, so the check pins pandas 2 rather than this project's pandas.

Runs the reference pandas code published with every objective question against the released
synthetic user it belongs to, with the paper's own `data_utils.py` (downloaded at the pinned commit
and checked against its sha256). A question is kept when the result, written the way the paper
compares answers (two decimals, zero as "0"), equals the published label under both readings of
"today": the last date of the table being filtered (what `ChiaDataFrame.during` does) and the last
date of the whole record (what the prompt tells the model). Two adaptations make the 2024 code run
on the released files: filtered frames keep their `ChiaDataFrame` class, and the `datetime` column
the code refers to is restored next to the index.

The code is run for what each question asks, which it does not always compute:

- "on days when ..." passes the qualifying days to `during`, which keeps every day from the first
  of them to the last, the days that do not qualify included. It is run here keeping only the
  qualifying days, so a label computed over the whole span no longer matches and is dropped.
- "When was my furthest run?" is labelled with the distance, not the date. A reply that names the
  date cannot match, so every question that asks "when" is dropped.
- The code's one threshold test does not always say what the question says: "sleep hours less
  than 2" tested as `sleep_minutes > 2*60`, "minutes of light sleep" tested on total
  `sleep_minutes`. It is run with the comparison and the sleep column the question states
  (`as_asked`), so a label computed with the other one no longer matches and is dropped.

This executes the downloaded reference code (`eval` of the `code` column). It is a maintenance
step, not part of a run; the bank itself is built from `verified_rows.json` without executing it.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import urllib.request
import warnings

from generator.phia.prepare_data import COMMIT, PERSONAS, REPO, VERIFIED_ROWS, source_dir

DATA_UTILS_SHA256 = "bd5ab45ed36f441eb1d2ba91ab0c68045eb3ab108aa49cef94d0cb9a6cb0faba"


def _load_data_utils():
    path = source_dir() / "data_utils.py"
    if not path.is_file():
        url = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/data_utils.py"
        with urllib.request.urlopen(url, timeout=120) as resp:  # noqa: S310 — fixed https URL
            path.write_bytes(resp.read())
    if hashlib.sha256(path.read_bytes()).hexdigest() != DATA_UTILS_SHA256:
        raise SystemExit(f"[phia] {path} is not the pinned data_utils.py")
    spec = importlib.util.spec_from_file_location("phia_data_utils", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


#: question wording → comparison, longest phrase first
_PHRASES = (
    (r"less than or equal to|at most|no more than", "<="),
    (r"greater than or equal to|at least|no less than", ">="),
    (r"less than|fewer than|below|under", "<"),
    (r"greater than|more than|above", ">"),
    (r"equals?|exactly|equal to", "=="),
)
_NUM = r"\d+(?:\.\d+)?"
_SLEEP_COLUMN = re.compile(
    r"\b(?:(?:light_|deep_|rem_)?sleep_(?:minutes|percent)|awake_(?:minutes|percent))\b"
)


def _asked_comparison(question: str) -> str | None:
    m = re.search(rf"({'|'.join(p for p, _ in _PHRASES)})\s+{_NUM}", question, re.I)
    return next((op for p, op in _PHRASES if re.fullmatch(p, m.group(1), re.I)), None) if m else None


def _asked_sleep_column(question: str) -> str | None:
    q = question.lower()
    m = re.search(r"\b(light|deep|rem|awake)\b", q)
    if not m:
        return "sleep_minutes" if re.search(r"\bslept\b|\bsleep (?:hours|minutes)\b|(?:hours|minutes) of sleep", q) else None
    stage = m.group(1)
    unit = "percent" if re.search(rf"\b{stage}(?: sleep)? percent", q) else "minutes"
    return f"awake_{unit}" if stage == "awake" else f"{stage}_sleep_{unit}"


def as_asked(question: str, code: str) -> str:
    """`code` with its one threshold test made to use the comparison and sleep column the question states."""
    tests = list(re.finditer(rf"(<=|>=|==|<|>)\s*(?={_NUM})", code))
    if len(tests) != 1:
        return code
    op = _asked_comparison(question)
    if op:
        a, b = tests[0].span(1)
        code = code[:a] + op + code[b:]
    column = _asked_sleep_column(question)
    used = _SLEEP_COLUMN.findall(code)
    if column and len(used) == 1:
        code = re.sub(rf"\b{used[0]}\b", column, code)
    return code


def _norm(v) -> str:
    s = str(v)
    try:
        f = float(s)
    except ValueError:
        return s
    return "0" if f == 0 else f"{f:.2f}"


def verified_rows() -> dict[str, dict]:
    import numpy as np
    import pandas as pd

    warnings.filterwarnings("ignore")
    du = _load_data_utils()
    du.ChiaDataFrame._constructor = property(lambda self: du.ChiaDataFrame)
    per_table = du.ChiaDataFrame.during

    def value(v):
        if isinstance(v, pd.DataFrame):
            return len(v)
        if isinstance(v, pd.Series):
            if len(v) == 0:
                return 0
            return v.iloc[0] if v.nunique(dropna=False) == 1 else v.tolist()
        return v.item() if isinstance(v, np.generic) else v

    src = source_dir()
    out: dict[str, dict] = {}
    for persona, user in PERSONAS.items():
        s, a, profile = du.load_persona(str(src / f"synthetic_wearable_users/summary_df_{user}.csv"),
                                        str(src / f"synthetic_wearable_users/exercise_df_{user}.csv"))
        s = du.ChiaDataFrame(s.assign(datetime=s.index))
        a = du.ChiaDataFrame(a.assign(startTime=a.index, datetime=a.index.normalize()))
        record_end = max(s.index.max().date(), a.index.max().date())

        def reading(today_is_record_end: bool):
            def during(self, expr, last_days_alt=False):
                if isinstance(expr, str) and today_is_record_end:
                    start, end = self._get_date_range(expr, record_end)
                    d = pd.Series(self.index.date, index=self.index)
                    return self[(d >= start) & (d <= end)]
                if isinstance(expr, pd.Series):  # "on days when ...": those days, not the span between
                    days = set(pd.to_datetime(expr).dt.date)
                    return self.loc[np.array([d in days for d in self.index.date], dtype=bool)]
                return per_table(self, expr, last_days_alt)

            return during

        questions = pd.read_csv(src / f"data/auto_eval/{persona}_final_v2.csv")
        rows = []
        for i, q in questions.iterrows():
            if q["question"].strip().lower().startswith("when"):
                continue
            code = as_asked(q["question"], q["code"])
            env = {"daily_metrics": s, "exercise_entries": a, "profile": profile, "pd": pd, "np": np}
            got = []
            for during in (reading(False), reading(True)):
                du.ChiaDataFrame.during = during
                try:
                    got.append(_norm(value(eval(code, env))))  # noqa: S307 — the paper's reference code
                except Exception:  # noqa: BLE001 — code that does not run reproduces nothing
                    got.append(None)
            du.ChiaDataFrame.during = per_table
            if got[0] == got[1] == _norm(q["label"]):
                rows.append(int(i))
        out[persona] = {"user": user, "rows": rows}
        print(f"[phia] {persona} (user {user}): {len(rows)} / {len(questions)} reproduce")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true", help=f"overwrite {VERIFIED_ROWS.name}")
    args = ap.parse_args()
    rows = verified_rows()
    current = json.loads(VERIFIED_ROWS.read_text(encoding="utf-8"))
    print("[phia] matches verified_rows.json" if rows == current else "[phia] differs from verified_rows.json")
    if args.write:
        VERIFIED_ROWS.write_text(json.dumps(rows, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main()

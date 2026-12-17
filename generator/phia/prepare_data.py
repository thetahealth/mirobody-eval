"""PHIA objective queries: fetch the released files and build the question bank.

    uv run python -m generator.phia.prepare_data

PHIA ("Transforming Wearable Data into Personal Health Insights using Large Language Model
Agents", Merrill et al., arXiv:2406.06464) released 4,000 objective queries: 1,000 for each of
four synthetic wearable users, each with an answer and the pandas code that computed it. The data
is CC BY-NC 4.0, so it is not vendored here: this script downloads the files from the paper's
repository at a pinned commit, checks every file's sha256, and writes the bank to
`<user_data_dir>/_banks/<commit>/`, where the Web UI and the runner find it.

Only 2,709 of the 4,000 questions are kept: those whose published answer is what the question
asks, computed from the released user files under both readings of "today" (the last date of each
table, and the last date of the whole record). Of the 1,291 dropped, 1,103 do not reproduce at all,
mostly means and medians over "the last N days" a few hundredths off because the released tables
are rounded to two decimals; graded by exact match at two decimals, as the paper does, a correct
computation would be marked wrong. 95 ask "when" but are labelled with a distance or a duration,
and 93 were computed for a different question: "on days when" something held counted over every
day from the first such day to the last, or a threshold tested otherwise than the question states
it ("less than 2 hours of sleep" tested as more than). `generator.phia.verify_labels` re-derives the list in `verified_rows.json`.

Datasets:
    objective-verified-20240302   2,709 questions (681 / 645 / 730 / 653 per user)
    sample200-20240302              200 questions, 50 per user, spread evenly over each user's list
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import urllib.request
from datetime import date, timedelta
from pathlib import Path

from evaluator.utils import paths

BENCHMARK = "phia"
REPO = "yahskapar/personal-health-insights-agent"
COMMIT = "c0abed8096641bd6dc2f8154f25558aa76a28453"
BATCH = COMMIT[:7]
QUESTION_DATE = "20240302"  # the date in the paper's result files for these 1,000-question runs

#: persona → synthetic user, as the paper's result files pair them
PERSONAS = {
    "health_behavior": 465,
    "sedentary_sleeper": 333,
    "inactive_insomniacs": 171,
    "active_achiver": 41,
}

#: every file read, with the sha256 it had at COMMIT
FILES = {
    "data/auto_eval/active_achiver_final_v2.csv": "d673d9cdf0d011bafbc8b657074787e5bd237cf5b7641f3b7e592e5a7bfc7a31",
    "data/auto_eval/health_behavior_final_v2.csv": "6f8709f12c173680cf22596bec6241932b01560bf7e33a9402bcd79b41ff6216",
    "data/auto_eval/inactive_insomniacs_final_v2.csv": "04929f4d3eeb6b8e4810dfcb5a59b10630df6ae631e6fe741f7b83ad87aef3aa",
    "data/auto_eval/sedentary_sleeper_final_v2.csv": "5e8ecdeb775b40ff2f2873f93e8ddc043337c702b2f865cb4eb05f7507cb354e",
    "synthetic_wearable_users/summary_df_41.csv": "e154c0605b145b20beeaeb8ff68b46f10b026cc0611586c990e5bae0614d8942",
    "synthetic_wearable_users/summary_df_171.csv": "90c8e0039cc15facbb691404644b773f9303506109e0ed8b8405d0612d3f1af8",
    "synthetic_wearable_users/summary_df_333.csv": "99b7c371a2a17fc6bbe1abd53360220b96c95b2c830075985f0c1c6d7082218d",
    "synthetic_wearable_users/summary_df_465.csv": "e13b7e43bc62aab56dff1a1cbc7c1b725011da9dfcd908d0d91a832bcde1e706",
    "synthetic_wearable_users/exercise_df_41.csv": "6d6d4a47681c12326d544b2e68aec1c7238e61cbca40ca3d2bc8a182fa90fa8a",
    "synthetic_wearable_users/exercise_df_171.csv": "0075215feeaa37d6875b816cbe9cba141497392e75aba839b6732f9e55ada487",
    "synthetic_wearable_users/exercise_df_333.csv": "02bcec180dba36d62da198e08704ff1467bdaeb766caa9c32b0e3fe487cb68b5",
    "synthetic_wearable_users/exercise_df_465.csv": "b9669d9af9e953a4ee2ef6b35fa076a52e77609db5fb9b3007f0cf6e4ce23ff0",
}

FULL = f"objective-verified-{QUESTION_DATE}"
SAMPLE = f"sample200-{QUESTION_DATE}"
SAMPLE_PER_USER = 50
#: The same questions with the data in a mirobody deployment instead of the prompt
#: (`generator.phia.ingest_mirobody` puts it there).
INGESTED_FULL = f"ingested-{FULL}"
INGESTED_SAMPLE = f"ingested-{SAMPLE}"

VERIFIED_ROWS = Path(__file__).with_name("verified_rows.json")
PROFILE_COLUMNS = ("age", "gender", "weight_kg", "height_cm")

PROMPT = """\
Here is one person's data from a fitness tracker: a profile, a daily summary and an exercise log.
The data ends on {today}. Read "today" as {today}, "yesterday" as {yesterday}, and "the last N days" \
as the N days ending today (the last 7 days are {week_start} to {today}).

Profile: age {age}, gender {gender}, height {height_cm} cm, weight {weight_kg} kg.

Daily summary, one row per day. Sleep, awake and active-zone figures are minutes; the *_percent \
columns are shares of that night's sleep; bed_time and wake_up_time are timestamps.
```csv
{summary}```

Exercise log, one row per workout. duration is minutes, distance miles, speed miles per hour, \
elevationGain metres, averageHeartRate beats per minute.
```csv
{exercise}```

Question: {question}

Work it out from the data above. End your reply with one line "ANSWER: <answer>", giving a number \
to two decimal places, or the activity name if the question asks for one."""

#: The question alone: the data is in the deployment, and "today" is pinned by the target's `as_of`.
INGESTED_PROMPT = """\
{question}

Use my health records. Read "the last N days" as the N days ending today. End your reply with one \
line "ANSWER: <answer>", giving a number to two decimal places, or the activity name if the question \
asks for one."""


def source_dir() -> Path:
    return paths.user_data_dir(BENCHMARK) / "source" / BATCH


def bank_dir() -> Path:
    return paths.user_data_dir(BENCHMARK) / paths.BANKS_DIRNAME / BATCH


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch(*, force: bool = False) -> None:
    """Download every file at COMMIT and refuse any whose sha256 differs from the pinned one."""
    for rel, want in FILES.items():
        dest = source_dir() / rel
        if dest.is_file() and not force and _sha256(dest.read_bytes()) == want:
            continue
        url = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{rel}"
        with urllib.request.urlopen(url, timeout=120) as resp:  # noqa: S310 — fixed https URL
            data = resp.read()
        got = _sha256(data)
        if got != want:
            raise SystemExit(f"[phia] {rel}: sha256 {got} is not the pinned {want}; refusing to use it")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    print(f"[phia] {len(FILES)} files at {REPO}@{BATCH} verified -> {source_dir()}")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _table(rows: list[dict[str, str]], drop: tuple[str, ...]) -> str:
    if not rows:
        return "(no rows)\n"
    cols = [c for c in rows[0] if c not in drop]
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(cols)
    for r in rows:
        w.writerow([r[c] for c in cols])
    return buf.getvalue()


def user_context(summary: list[dict[str, str]], exercise: list[dict[str, str]]) -> dict[str, str]:
    """Everything the prompt says about one user: profile, both tables, and what 'today' is."""
    last = max([r["datetime"][:10] for r in summary] + [r["date"][:10] for r in exercise])
    today = date.fromisoformat(last)
    first = summary[0]
    return {
        "today": today.isoformat(),
        "yesterday": (today - timedelta(days=1)).isoformat(),
        "week_start": (today - timedelta(days=6)).isoformat(),
        "age": first["age"],
        "gender": first["gender"],
        "height_cm": first["height_cm"],
        "weight_kg": first["weight_kg"],
        "summary": _table(summary, ("pseudo_id2", *PROFILE_COLUMNS)),
        "exercise": _table(exercise, ("pseudo_id2",)),
    }


def _answer_type(label: str) -> str:
    try:
        float(label)
        return "number"
    except ValueError:
        return "text"


def mirobody_account(user: int) -> str:
    """The deployment account holding one PHIA user, tied to the source commit."""
    return f"phia-{BATCH}-u{user}@mirobody-eval.test"


def ingested(case: dict, user: int, today: str) -> dict:
    """*case* with the data taken out of the prompt and the account and day it is asked on."""
    question = case["description"]
    return {
        **case,
        "user": {
            "type": "manual",
            "strict_inputs": [INGESTED_PROMPT.format(question=question)],
            "target_overrides": {"mirobody": {"user_email": mirobody_account(user), "as_of": today}},
        },
    }


def build_cases(src: Path) -> list[dict]:
    """One case per kept question, in persona order and then the order of the paper's file."""
    verified = json.loads(VERIFIED_ROWS.read_text(encoding="utf-8"))
    cases: list[dict] = []
    for persona, user in PERSONAS.items():
        ctx = user_context(
            _read_csv(src / f"synthetic_wearable_users/summary_df_{user}.csv"),
            _read_csv(src / f"synthetic_wearable_users/exercise_df_{user}.csv"),
        )
        questions = _read_csv(src / f"data/auto_eval/{persona}_final_v2.csv")
        for row in verified[persona]["rows"]:
            q = questions[row]
            question, label = q["question"].strip(), q["label"].strip()
            kind = _answer_type(label)
            cases.append({
                "id": f"phia_u{user}_q{row:04d}",
                "title": question[:80],
                "description": question,
                "user": {"type": "manual", "strict_inputs": [PROMPT.format(question=question, **ctx)]},
                "eval": {"evaluator": "exact_answer", "answer_type": kind, "expected": label},
                "tags": [f"persona:{persona}", f"user:{user}", f"answer:{kind}"],
            })
    return cases


def sample(cases: list[dict]) -> list[dict]:
    """SAMPLE_PER_USER questions per user, spread evenly over that user's list (deterministic)."""
    out: list[dict] = []
    for user in PERSONAS.values():
        mine = [c for c in cases if f"user:{user}" in c["tags"]]
        step = len(mine) / SAMPLE_PER_USER
        out.extend(mine[int(i * step)] for i in range(SAMPLE_PER_USER))
    return out


def todays(src: Path) -> dict[int, str]:
    """Each user's "today": the last date of the record, the day all of that user's questions are asked on."""
    return {
        user: user_context(
            _read_csv(src / f"synthetic_wearable_users/summary_df_{user}.csv"),
            _read_csv(src / f"synthetic_wearable_users/exercise_df_{user}.csv"),
        )["today"]
        for user in PERSONAS.values()
    }


def banks(cases: list[dict], today: dict[int, str]) -> dict[str, list[dict]]:
    """Every dataset: the baseline pair, and the same questions asked of an ingested deployment."""
    def user_of(case: dict) -> int:
        return int(next(t for t in case["tags"] if t.startswith("user:"))[5:])

    moved = [ingested(c, user_of(c), today[user_of(c)]) for c in cases]
    return {FULL: cases, SAMPLE: sample(cases), INGESTED_FULL: moved, INGESTED_SAMPLE: sample(moved)}


def write_banks(cases: list[dict], today: dict[int, str]) -> None:
    bank_dir().mkdir(parents=True, exist_ok=True)
    for name, rows in banks(cases, today).items():
        path = bank_dir() / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for c in rows:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        print(f"[phia] {name}: {len(rows)} questions -> {path}")


def ready() -> bool:
    return all((bank_dir() / f"{name}.jsonl").is_file() for name in (FULL, SAMPLE, INGESTED_FULL, INGESTED_SAMPLE))


def missing_users(benchmark: str, dataset: str) -> list[str]:
    """Web UI hook: what a run still needs (the whole bank, or nothing)."""
    return [] if ready() else [f"{REPO}@{BATCH}"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", help="accepted for the Web UI; one fetch builds every dataset")
    ap.add_argument("--benchmark", default=BENCHMARK)
    ap.add_argument("--banks-only", action="store_true", help="same as no flag: the bank is all there is")
    ap.add_argument("--force", action="store_true", help="download and rebuild even if present")
    args = ap.parse_args()
    if ready() and not args.force:
        print(f"[phia] bank already prepared in {bank_dir()}")
        return
    fetch(force=args.force)
    write_banks(build_cases(source_dir()), todays(source_dir()))


if __name__ == "__main__":
    main()

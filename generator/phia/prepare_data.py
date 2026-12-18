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
    ingested-<either>               the same, asked of a mirobody deployment holding the data

Version 2 (`*-v2-20240302`, same questions) grades an answer that says the same thing another way
as correct — a number in another unit of the same quantity, an activity name in another form — and
adds two ways of asking:
    ingested-<either>-v2-20240302   the question, plus the record's units and "nothing recorded is 0"
    code-<either>-v2-20240302       for `llm_api`: no data in the prompt, the tables in a Python tool
The unsuffixed datasets are unchanged, so earlier scores stay comparable with reruns of them.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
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

#: Version 2: equivalent answers graded correct, the ingested prompt states units and the zero
#: rule, and the code tier. `ingested-*-v2` asks the same accounts as `ingested-*`.
V2 = "v2"
FULL_V2 = f"objective-verified-{V2}-{QUESTION_DATE}"
SAMPLE_V2 = f"sample200-{V2}-{QUESTION_DATE}"
INGESTED_FULL_V2 = f"ingested-{FULL_V2}"
INGESTED_SAMPLE_V2 = f"ingested-{SAMPLE_V2}"
CODE_FULL_V2 = f"code-{FULL_V2}"
CODE_SAMPLE_V2 = f"code-{SAMPLE_V2}"
ALL = (
    FULL, SAMPLE, INGESTED_FULL, INGESTED_SAMPLE,
    FULL_V2, SAMPLE_V2, INGESTED_FULL_V2, INGESTED_SAMPLE_V2, CODE_FULL_V2, CODE_SAMPLE_V2,
)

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


#: v2's ingested prompt: what the baseline prompt says about units, and what an empty record means.
#: The deployment may show a figure in another unit than it was written in (sleep minutes as hours).
INGESTED_PROMPT_V2 = """\
{question}

Use my health records. Read "the last N days" as the N days ending today. My tracker records sleep, \
awake, workout and active-zone figures in minutes, distance in miles, speed in miles per hour, \
elevation gain in metres and heart rate in beats per minute; answer in those units unless the \
question names another. If my records hold nothing that matches what is asked (no such activity, \
no such day), the answer is 0. End your reply with one line "ANSWER: <answer>", giving a number to \
two decimal places, or the activity name if the question asks for one."""

#: v2's code tier: the profile, "today" and the two tables' columns, the rows only in the tool.
CODE_PROMPT = """\
Here is one person's data from a fitness tracker: a profile, a daily summary and an exercise log. \
The two tables are pandas DataFrames, `summary` and `exercise`, in the `run_python` tool; read them \
there. The data ends on {today}. Read "today" as {today}, "yesterday" as {yesterday}, and "the last \
N days" as the N days ending today (the last 7 days are {week_start} to {today}).

Profile: age {age}, gender {gender}, height {height_cm} cm, weight {weight_kg} kg.

`summary`, one row per day: {summary_columns}. Sleep, awake and active-zone figures are minutes; \
the *_percent columns are shares of that night's sleep; bed_time and wake_up_time are timestamps.

`exercise`, one row per workout: {exercise_columns}. duration is minutes, distance miles, speed \
miles per hour, elevationGain metres, averageHeartRate beats per minute.

Question: {question}

Work it out by running Python over the tables. End your reply with one line "ANSWER: <answer>", \
giving a number to two decimal places, or the activity name if the question asks for one."""

#: Column → the unit its values are in, for the columns a unit can be converted from.
COLUMN_UNITS = {
    **{c: "min" for c in (
        "duration", "rem_sleep_minutes", "deep_sleep_minutes", "awake_minutes", "light_sleep_minutes",
        "sleep_minutes", "fatburn_active_zone_minutes", "cardio_active_zone_minutes",
        "peak_active_zone_minutes", "active_zone_minutes", "activeZoneMinutes",
    )},
    **{c: "%" for c in ("deep_sleep_percent", "rem_sleep_percent", "awake_percent", "light_sleep_percent")},
    "distance": "mi",
    "speed": "mph",
    "elevationGain": "m",
    "calories": "kcal",
    "weight_kg": "kg",
    "height_cm": "cm",
}
_AGGREGATE_RE = re.compile(
    r"\[['\"](\w+)['\"]\](?:\[-?\d*:?-?\d*\])?(?:\.(?:sum|mean|max|min|median|std)\(\))?\s*$"
)


def answer_unit(code: str) -> str | None:
    """The unit of the published answer: that of the column the reference code reads last, when
    the code ends by summing, averaging or picking values of it (`['duration'][-1]`,
    `['distance'][:3].sum()`); None for counts and the rest."""
    m = _AGGREGATE_RE.search(code.strip())
    return COLUMN_UNITS.get(m.group(1)) if m else None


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
        "summary_columns": ", ".join(c for c in summary[0] if c not in ("pseudo_id2", *PROFILE_COLUMNS)),
        "exercise_columns": ", ".join(c for c in (exercise[0] if exercise else {}) if c != "pseudo_id2"),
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


def ingested(case: dict, user: int, today: str, version: str | None = None) -> dict:
    """*case* with the data taken out of the prompt and the account and day it is asked on."""
    prompt = INGESTED_PROMPT_V2 if version == V2 else INGESTED_PROMPT
    return {
        **case,
        "user": {
            "type": "manual",
            "strict_inputs": [prompt.format(question=case["description"])],
            "target_overrides": {"mirobody": {"user_email": mirobody_account(user), "as_of": today}},
        },
    }


def graded_v2(case: dict) -> dict:
    """*case* graded as version 2 does: an equivalent answer is correct."""
    return {**case, "eval": {**case["eval"], "equivalent": True}}


def coded(case: dict, user: int, ctx: dict[str, str]) -> dict:
    """*case* asked of a bare model that reads the tables by running Python (`phia/python`)."""
    return {
        **case,
        "user": {
            "type": "manual",
            "strict_inputs": [CODE_PROMPT.format(question=case["description"], **ctx)],
            "target_overrides": {"llm_api": {"tool_group": "phia/python", "tool_context": {"user": user}}},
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
            grading = {"evaluator": "exact_answer", "answer_type": kind, "expected": label}
            unit = answer_unit(q["code"]) if kind == "number" else None
            if unit:
                grading["unit"] = unit
            cases.append({
                "id": f"phia_u{user}_q{row:04d}",
                "title": question[:80],
                "description": question,
                "user": {"type": "manual", "strict_inputs": [PROMPT.format(question=question, **ctx)]},
                "eval": grading,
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


def contexts(src: Path) -> dict[int, dict[str, str]]:
    """Each user's prompt context; its "today" is the last date of the record, the day all of that
    user's questions are asked on."""
    return {
        user: user_context(
            _read_csv(src / f"synthetic_wearable_users/summary_df_{user}.csv"),
            _read_csv(src / f"synthetic_wearable_users/exercise_df_{user}.csv"),
        )
        for user in PERSONAS.values()
    }


def _strip_unit(case: dict) -> dict:
    """The unsuffixed datasets as they were before v2 existed: no `unit` in the grading."""
    return {**case, "eval": {k: v for k, v in case["eval"].items() if k != "unit"}}


def banks(cases: list[dict], ctx: dict[int, dict[str, str]]) -> dict[str, list[dict]]:
    """Every dataset: the baseline pair, the same questions asked of an ingested deployment, and v2."""
    def user_of(case: dict) -> int:
        return int(next(t for t in case["tags"] if t.startswith("user:"))[5:])

    v1 = [_strip_unit(c) for c in cases]
    moved = [ingested(c, user_of(c), ctx[user_of(c)]["today"]) for c in v1]
    v2 = [graded_v2(c) for c in cases]
    moved_v2 = [ingested(c, user_of(c), ctx[user_of(c)]["today"], V2) for c in v2]
    code_v2 = [coded(c, user_of(c), ctx[user_of(c)]) for c in v2]
    return {
        FULL: v1, SAMPLE: sample(v1), INGESTED_FULL: moved, INGESTED_SAMPLE: sample(moved),
        FULL_V2: v2, SAMPLE_V2: sample(v2), INGESTED_FULL_V2: moved_v2, INGESTED_SAMPLE_V2: sample(moved_v2),
        CODE_FULL_V2: code_v2, CODE_SAMPLE_V2: sample(code_v2),
    }


def write_banks(cases: list[dict], ctx: dict[int, dict[str, str]]) -> None:
    bank_dir().mkdir(parents=True, exist_ok=True)
    for name, rows in banks(cases, ctx).items():
        path = bank_dir() / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for c in rows:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        print(f"[phia] {name}: {len(rows)} questions -> {path}")


def ready() -> bool:
    return all((bank_dir() / f"{name}.jsonl").is_file() for name in ALL)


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
    write_banks(build_cases(source_dir()), contexts(source_dir()))


if __name__ == "__main__":
    main()

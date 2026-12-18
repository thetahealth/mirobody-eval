"""Put PHIA's four synthetic users into a mirobody deployment, for the `ingested-*` datasets.

    uv run python -m generator.phia.ingest_mirobody --base-url http://localhost:18080

The `ingested-*` datasets ask the same questions as the baseline ones without the data in the
prompt: the data is in the deployment, and the agent has to find it with its own tools. This
script creates one account per PHIA user and writes that user's profile, daily summary and
workout log through `POST /api/data`, then reads everything back and refuses to finish unless
the deployment holds exactly what was written (less any reading it refused as out of range, which
is listed; none of PHIA's are) and its catalogue lookup (the read authority
behind `query_health_indicators`) finds every indicator under the name it was written with.

One account per user is enough here: all of a user's questions share one "today", the last date
of the record, so no question can see data from after its own day.

**Names.** Each column is written under a plain English name, chosen so that the deployment's
resolver codes it to the right LOINC term where one exists (`Steps`, `Resting heart rate`,
`Deep sleep`) and leaves it uncoded, but findable by name, where none does (`Active zone
minutes`, `Stress management score`). Three spellings were avoided because the resolver codes
them wrongly: `gender` (to sex hormone binding globulin), `exercise count` (to exercise
duration) and a bare `speed` in mph (to amphetamines). A workout is written as one reading per
field, named after its activity (`Run workout distance`, `Aerobic Workout duration`), spanning
the workout's start and end: the activity is part of every workout question, and the name is
the one place the agent's lookup shows it.

Run it again at any time: the deployment ignores a reading it already holds.
"""

from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path

from evaluator.utils import mirobody_stack
from evaluator.utils.mirobody_http import Holding, MirobodyHTTP, MirobodyHTTPError, put

from .prepare_data import PERSONAS, _read_csv, fetch, mirobody_account, source_dir

#: Daily summary column → (indicator name, unit). Columns not listed are the profile and ids.
SUMMARY = {
    "resting_heart_rate": ("Resting heart rate", "bpm"),
    "heart_rate_variability": ("Heart rate variability", "ms"),
    "fatburn_active_zone_minutes": ("Fat burn active zone minutes", "min"),
    "cardio_active_zone_minutes": ("Cardio active zone minutes", "min"),
    "peak_active_zone_minutes": ("Peak active zone minutes", "min"),
    "active_zone_minutes": ("Active zone minutes", "min"),
    "steps": ("Steps", None),
    "rem_sleep_minutes": ("REM sleep", "min"),
    "deep_sleep_minutes": ("Deep sleep", "min"),
    "awake_minutes": ("Awake time", "min"),
    "light_sleep_minutes": ("Light sleep", "min"),
    "sleep_minutes": ("Sleep duration", "min"),
    "bed_time": ("Bedtime", None),
    "wake_up_time": ("Wake-up time", None),
    "stress_management_score": ("Stress management score", None),
    "deep_sleep_percent": ("Deep sleep percentage", "%"),
    "rem_sleep_percent": ("REM sleep percentage", "%"),
    "awake_percent": ("Awake percentage", "%"),
    "light_sleep_percent": ("Light sleep percentage", "%"),
}

#: Profile column → (indicator name, unit), written once, on the first day of the record.
PROFILE = {
    "age": ("Age", "years"),
    "gender": ("Sex", None),
    "weight_kg": ("Body weight", "kg"),
    "height_cm": ("Body height", "cm"),
}

#: Workout column → (field name after the activity, unit).
EXERCISE = {
    "duration": ("duration", "min"),
    "averageHeartRate": ("average heart rate", "bpm"),
    "elevationGain": ("elevation gain", "m"),
    "distance": ("distance", "mi"),
    "calories": ("calories", "kcal"),
    "steps": ("steps", None),
    "activeZoneMinutes": ("active zone minutes", "min"),
    "speed": ("speed", "mph"),
}

_SUMMARY_KNOWN = {"pseudo_id2", "datetime", "height_cm", *SUMMARY, *PROFILE}
_EXERCISE_KNOWN = {"pseudo_id2", "date", "activityName", "startTime", "endTime", *EXERCISE}


def workout_name(activity: str, field: str) -> str:
    activity = activity.strip()
    kind = activity if activity.lower().endswith("workout") else f"{activity} workout"
    return f"{kind} {field}"


def _iso(stamp: str) -> str:
    """`2023-10-02 07:50:00` → `2023-10-02T07:50:00` (no offset: the deployment reads it as UTC)."""
    return stamp.strip().replace(" ", "T")


def _record(name: str, value: str, unit: str | None, time: str, end: str | None = None) -> dict:
    rec = {"indicator": name, "value": value, "time": time}
    if unit:
        rec["unit"] = unit
    if end:
        rec["end_time"] = end
    return rec


def records(summary: list[dict[str, str]], exercise: list[dict[str, str]]) -> list[dict]:
    """Every reading of one user, values as the released files print them. An empty cell is no reading."""
    unknown = (set(summary[0]) - _SUMMARY_KNOWN) | (set(exercise[0]) - _EXERCISE_KNOWN if exercise else set())
    if unknown:
        raise ValueError(f"columns with no indicator name: {sorted(unknown)}")
    out: list[dict] = []
    first = summary[0]
    for col, (name, unit) in PROFILE.items():
        out.append(_record(name, first[col], unit, first["datetime"][:10]))
    for row in summary:
        day = row["datetime"][:10]
        for col, (name, unit) in SUMMARY.items():
            if row.get(col, "").strip():
                out.append(_record(name, row[col].strip(), unit, day))
    for row in exercise:
        start, end = _iso(row["startTime"]), _iso(row["endTime"])
        for col, (field, unit) in EXERCISE.items():
            if row.get(col, "").strip():
                out.append(_record(workout_name(row["activityName"], field), row[col].strip(), unit, start, end))
    return out


def user_records(src: Path, user: int) -> list[dict]:
    return records(
        _read_csv(src / f"synthetic_wearable_users/summary_df_{user}.csv"),
        _read_csv(src / f"synthetic_wearable_users/exercise_df_{user}.csv"),
    )


async def run(base_url: str) -> list[Holding]:
    fetch()
    held = []
    async with mirobody_stack.exclusive(base_url), MirobodyHTTP(base_url) as api:
        for user in PERSONAS.values():
            holding = await put(api, mirobody_account(user), user_records(source_dir(), user))
            print(f"[phia] {holding.summary()}")
            held.append(holding)
    return held


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--base-url",
        default=os.environ.get("MIROBODY_BASE_URL", "http://localhost:18080"),
        help="the deployment (default: $MIROBODY_BASE_URL, else http://localhost:18080)",
    )
    args = ap.parse_args()
    try:
        checks = asyncio.run(run(args.base_url))
    except MirobodyHTTPError as e:
        raise SystemExit(f"[phia] the deployment refused: {e}") from e
    bad = [c for c in checks if not c.ok]
    if bad:
        raise SystemExit(f"[phia] {len(bad)} of {len(checks)} accounts do not hold what was written; see above")
    print(f"[phia] {len(checks)} accounts ready on {args.base_url}")


if __name__ == "__main__":
    main()

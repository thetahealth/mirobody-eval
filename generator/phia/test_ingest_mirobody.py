"""PHIA → mirobody readings, on made-up rows. Pure logic, no network.

    pytest generator/phia/test_ingest_mirobody.py -v
"""

from __future__ import annotations

import pytest

from generator.phia import ingest_mirobody as im

SUMMARY = [
    {"pseudo_id2": "7", "datetime": "2023-10-01", "age": "43", "gender": "Female", "weight_kg": "74",
     "height_cm": "149", "steps": "5820.81", "sleep_minutes": "571.75", "bed_time": "2023-10-01 23:09:28"},
    {"pseudo_id2": "7", "datetime": "2023-10-03", "age": "43", "gender": "Female", "weight_kg": "74",
     "height_cm": "149", "steps": "", "sleep_minutes": "496.77", "bed_time": ""},
]
EXERCISE = [
    {"pseudo_id2": "7", "date": "2023-10-04", "duration": "21.33", "activityName": "Run",
     "startTime": "2023-10-04 16:39:00", "endTime": "2023-10-04 17:00:00", "distance": "2.1", "speed": ""},
    {"pseudo_id2": "7", "date": "2023-10-05", "duration": "30", "activityName": "Aerobic Workout",
     "startTime": "2023-10-05 07:00:00", "endTime": "2023-10-05 07:30:00", "distance": "0.0", "speed": "0.0"},
]


def test_records_keep_values_as_printed_and_skip_empty_cells():
    recs = im.records(SUMMARY, EXERCISE)
    names = [(r["indicator"], r["value"], r["time"]) for r in recs]
    assert ("Steps", "5820.81", "2023-10-01") in names
    assert not any(n == "Steps" and t == "2023-10-03" for n, _, t in names)  # empty cell: no reading
    assert ("Bedtime", "2023-10-01 23:09:28", "2023-10-01") in names
    assert {"indicator": "Sleep duration", "value": "496.77", "time": "2023-10-03", "unit": "min"} in recs


def test_profile_is_written_once_on_the_first_day():
    recs = im.records(SUMMARY, EXERCISE)
    profile = [r for r in recs if r["indicator"] in {"Age", "Sex", "Body weight", "Body height"}]
    assert [(r["indicator"], r["value"], r["time"]) for r in profile] == [
        ("Age", "43", "2023-10-01"), ("Sex", "Female", "2023-10-01"),
        ("Body weight", "74", "2023-10-01"), ("Body height", "149", "2023-10-01"),
    ]


def test_a_workout_is_one_reading_per_field_named_after_its_activity_spanning_the_workout():
    recs = im.records(SUMMARY, EXERCISE)
    run = [r for r in recs if r["indicator"].startswith("Run workout")]
    assert {r["indicator"] for r in run} == {"Run workout duration", "Run workout distance"}
    assert all(r["time"] == "2023-10-04T16:39:00" and r["end_time"] == "2023-10-04T17:00:00" for r in run)
    assert {r["indicator"] for r in recs if r["indicator"].startswith("Aerobic")} == {
        "Aerobic Workout duration", "Aerobic Workout distance", "Aerobic Workout speed"
    }


def test_no_name_the_resolver_is_known_to_miscode():
    names = {n for n, _ in im.SUMMARY.values()} | {n for n, _ in im.PROFILE.values()}
    names |= {im.workout_name("Run", f) for f, _ in im.EXERCISE.values()}
    assert not {n.lower() for n in names} & {"gender", "exercise count", "speed"}


def test_a_column_without_a_name_is_refused():
    with pytest.raises(ValueError, match="vo2"):
        im.records([{**SUMMARY[0], "vo2": "40"}], EXERCISE)

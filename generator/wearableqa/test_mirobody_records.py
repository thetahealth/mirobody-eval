"""WearableQA prompt → mirobody readings and the data-free prompt, on a made-up question. No network.

    pytest generator/wearableqa/test_mirobody_records.py -v
"""

from __future__ import annotations

import json

import pytest

from generator.wearableqa import mirobody_records as mr

PROMPT = (
    "You are given a user's demographics, wearable health sensor history, blood biomarker panel, a cohort "
    "reference distribution, and a multiple-choice question. Analyze the data carefully and select the single "
    "best answer.\n\n"
    "=== USER PROFILE ===\n  Age: 58, Sex: f, BMI: 39.7, Ethnicity: white\n\n"
    "=== SENSOR DATA (row: one line per day) ===\n"
    "  2024-05-15: RHR=68.0, Sleep(h)=8.74, Steps=8859\n"
    "  2024-05-16: Ex Count=0.000, RHR=70.0\n\n"
    "=== BLOOD BIOMARKER PANEL ===\n glu: 95.0, hscrp: 0.600\n\n"
    "=== COHORT REFERENCE (population percentiles) ===\n  rhr: p10=49.23, p50=59.8\n\n"
    "=== QUESTION ===\nBased on the most recent 28 days of data, is RHR rising?\n\n"
    "=== OPTIONS ===\nA. yes\nB. no"
)


def _day(date: str, **values: float) -> dict:
    return {"date": date, **{f: None for f in mr.SENSOR}, **values}


ROW = {"id": "q1", "question": PROMPT}
STRUCTURED = {
    "id": "q1",
    "end_date": "2024-05-16",
    "demographics": json.dumps({"age": 58.0, "sex": "f", "bmi": 39.71, "ethnicity": "white"}),
    "blood_panel": json.dumps({"glu": 95.0, "hscrp": 0.6, "tsh": 1.6}),
    "sensor_history": [
        _day("2024-05-15", rhr=68.0, sleep_duration=8.742, steps=8859.0, hrv=40.0),  # hrv hidden by the prompt
        _day("2024-05-16", exercise_count=0.0, rhr=70.0),
    ],
}


def test_readings_are_the_prompts_cells_valued_at_full_precision():
    recs = {(r["indicator"], r["time"]): r for r in mr.readings(ROW, STRUCTURED)}
    assert recs[("Sleep duration", "2024-05-15")] == {
        "indicator": "Sleep duration", "value": "8.742", "time": "2024-05-15", "unit": "h"
    }
    assert recs[("Steps", "2024-05-15")]["value"] == "8859"
    assert recs[("Number of exercise sessions", "2024-05-16")]["value"] == "0"
    assert ("Heart rate variability", "2024-05-15") not in recs  # in the record, withheld by the prompt
    assert ("TSH", "2024-05-16") not in recs  # not printed, not written


def test_profile_and_blood_panel_are_written_on_the_last_day():
    recs = {r["indicator"]: r for r in mr.readings(ROW, STRUCTURED)}
    assert recs["Body mass index"] == {"indicator": "Body mass index", "value": "39.71", "time": "2024-05-16",
                                       "unit": "kg/m2"}
    assert recs["Sex"]["value"] == "f" and recs["Age"]["value"] == "58"
    assert recs["Glucose"] == {"indicator": "Glucose", "value": "95", "time": "2024-05-16", "unit": "mg/dL"}
    assert recs["hs-CRP"]["value"] == "0.6"


def test_a_printed_value_that_is_not_the_structured_one_is_refused():
    bad = {**STRUCTURED, "sensor_history": [_day("2024-05-15", rhr=69.0, sleep_duration=8.742, steps=8859.0),
                                            STRUCTURED["sensor_history"][1]]}
    with pytest.raises(mr.Mismatch, match="RHR"):
        mr.readings(ROW, bad)


def test_prompt_keeps_cohort_question_and_options_and_drops_the_data():
    text = mr.prompt(ROW, "\n\nANSWER line please")
    assert text.startswith("My health records hold my demographics, my daily wearable metrics and a blood")
    assert "rhr: p10=49.23" in text and "is RHR rising?" in text and "B. no" in text
    assert "Steps=8859" not in text and "glu:" not in text and "Age: 58" not in text
    assert text.endswith("ANSWER line please")


def test_prompt_names_only_what_the_records_hold():
    no_series = PROMPT.split("=== SENSOR DATA")[0] + "=== BLOOD" + PROMPT.split("=== BLOOD")[1]
    assert mr.prompt({"id": "q1", "question": no_series}, "").startswith(
        "My health records hold my demographics and a blood biomarker panel."
    )


def test_the_same_readings_share_an_account_and_different_ones_do_not():
    recs = mr.readings(ROW, STRUCTURED)
    assert mr.account(recs, "38ddf7f") == mr.account(list(recs), "38ddf7f")
    assert mr.account(recs, "38ddf7f") != mr.account(recs[:-1], "38ddf7f")
    assert mr.account(recs, "38ddf7f").startswith("wqa-38ddf7f-")


def test_no_name_the_resolver_is_known_to_miscode():
    names = {n.lower() for n, _ in [*mr.SENSOR.values(), *mr.BLOOD.values()]}
    assert not names & {"gender", "exercise count", "speed"}

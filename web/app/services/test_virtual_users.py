"""Virtual Users page: extraction rules and reading users from the data directory."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from web.app.services import virtual_users as vu


def _profile(conditions=("Type 2 diabetes",)):
    return {
        "demographics": {"age": 54, "gender": "Male", "occupation": "Beekeeper", "location_type": "Rural"},
        "health_profile": {
            "summary": "A 54-year-old male beekeeper. Dr. Li follows him. Second sentence.",
            "physical_measurements": {"height": 178, "weight": 92, "bmi": 29.0},
            "lifestyle": {"smoking": "never"},
            "chronic_conditions": [{"diagnosis": c, "age_at_diagnosis": 50} for c in conditions],
        },
    }


def _device(indicator, day, value):
    return {"entry_type": "device_indicator", "time": f"{day}T08:00:00", "indicator": indicator,
            "device_type": "watch", "value": value, "unit": "u"}


def test_first_sentence_keeps_abbreviations_whole():
    assert vu.first_sentence("He is 7.2% at Dr. Li's clinic. Next one.") == "He is 7.2% at Dr. Li's clinic."


def test_weekly_means_skip_missing_readings_and_empty_weeks():
    device = vu.split_timeline({"entries": [
        _device("BodyWeight", "2024-01-01", 90.0),
        _device("BodyWeight", "2024-01-02", None),
        _device("BodyWeight", "2024-01-03", 92.0),
        _device("BodyWeight", "2024-01-08", None),  # a week with no reading: no point, not a 0
        _device("BodyWeight", "2024-01-15", 94.0),
    ]})["device"]
    s = vu.downsample_weekly(device, "BodyWeight")
    assert [p["v"] for p in s["points"]] == [91.0, 94.0]
    assert (s["raw_points"], s["value_points"]) == (5, 3)
    assert vu.downsample_weekly(device, "Missing") is None


def test_indicator_selection_uses_only_indicators_the_user_has():
    device = [vu.split_timeline({"entries": [_device(i, "2024-01-01", 1.0)]})["device"][0]
              for i in ("BodyWeight", "FastingBloodGlucose-FBG", "OtherA")]
    sel = vu.select_indicators(device, ["Type 2 diabetes", "Some unmapped condition"])
    assert sel["indicators"] == ["BodyWeight", "FastingBloodGlucose-FBG", "OtherA"]  # TIR/MG absent → not picked
    assert sel["disease_conditions"] == ["Type 2 diabetes"]
    assert sel["fallback"] is True


def test_any_status_other_than_normal_is_out_of_range():
    exams = vu.extract_exams([{"exam_date": "2024-02-01", "indicators": {
        "A": {"value": 1, "status": "normal"}, "B": {"value": 2, "status": "mild"}, "C": {"value": 3, "status": "severe"}}}])
    assert exams["abnormal_total"] == 2


def test_span_ignores_long_events():
    tl = vu.split_timeline({"entries": [
        _device("BodyWeight", "2024-01-01", 1.0), _device("BodyWeight", "2024-01-10", 1.0),
        {"entry_type": "event", "event": {"event_id": "e1", "event_type": "health_event", "event_name": "Statin",
                                          "start_date": "2020-01-01", "duration_days": 3650}},
    ]})
    assert vu.device_span(tl["device"])["days"] == 10


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("HOLYEVAL_USER_DATA_DIR", str(tmp_path))
    root = tmp_path / "eslbench"
    for name in ("user1_AT_demo", "user1-chat_AT_demo"):
        d = root / name
        d.mkdir(parents=True)
        (d / "profile.json").write_text(json.dumps(_profile()), encoding="utf-8")
        (d / "exam_data.json").write_text(json.dumps([{"exam_date": "2024-02-01", "indicators": {
            "HbA1c": {"value": 8.4, "unit": "%", "reference_range": "4-6", "status": "abnormal"}}}]), encoding="utf-8")
        (d / "timeline.json").write_text(json.dumps({"entries": [
            _device("BodyWeight", "2024-01-01", 90.0), _device("BodyWeight", "2024-01-09", 91.0)]}), encoding="utf-8")
    (root / "_banks").mkdir()
    monkeypatch.setattr(vu, "_dataset_membership", lambda: {"user1_AT_demo": [
        {"benchmark": "eslbench", "dataset": "ds", "cases": 2}]})
    return root


def test_lists_prepared_users_but_not_the_conversational_copies(data_dir):
    users = vu.list_users()
    assert [u["user"] for u in users] == ["user1_AT_demo"]
    u = users[0]
    assert u["email"] == "user1@demo" and u["blurb"] == "A 54-year-old male beekeeper."
    assert u["latest_exam"] == {"date": "2024-02-01", "indicators": 1, "abnormal": 1}
    assert u["datasets"][0]["cases"] == 2


def test_record_and_unknown_user(data_dir):
    rec = vu.get_user("user1_AT_demo")
    assert rec["series"][0]["indicator"] == "BodyWeight" and rec["span"]["days"] == 9
    assert vu.get_user("../etc") is None and vu.get_user("nobody_AT_demo") is None


def test_case_users_reads_every_target_identity():
    case = {"user": {"target_overrides": {
        "llm_api": {"tool_context": {"user_email": "user5@demo"}},
        "mirobody": {"user_email": "user5@demo"},
        "theta_api": {"email": "user6@demo"}}}}
    assert vu._case_users(case) == {"user5_AT_demo", "user6_AT_demo"}

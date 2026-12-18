"""WearableQA bank building, on made-up rows. Pure logic, no network.

    pytest generator/wearableqa/test_prepare_data.py -v
"""

from __future__ import annotations

from generator.wearableqa import prepare_data as wq

PROMPT = (
    "You are given a user's demographics, ... select the single best answer.\n"
    "=== USER PROFILE ===\nAge: 41\n\n=== SENSOR DATA (row: one line per day) ===\n"
    "2023-10-20: RHR=38.0, Steps=27858\n\n=== QUESTION ===\nBased on the most recent 28 days of data,\n"
    "which best describes the trend in resting heart rate?\n\n=== OPTIONS ===\nA. rising\nB. falling"
)


def _row(i: int, category: str = "trend") -> dict:
    return {
        "id": f"Pop_user_{i}_2024-01-01", "question": PROMPT, "choices": {"A": "rising", "B": "falling"},
        "answer": "B", "category": category, "reasoning_group": "data", "signal": "single",
        "grounding": "population", "representation": "row",
    }


def test_stem_is_the_question_section():
    assert wq.stem(PROMPT) == "Based on the most recent 28 days of data, which best describes the trend in resting heart rate?"


def test_case_keeps_the_prompt_and_appends_only_the_answer_line_request():
    case = wq.to_case(_row(1))
    sent = case["user"]["strict_inputs"][0]
    assert sent.startswith(PROMPT) and sent[len(PROMPT):] == wq.ANSWER_INSTRUCTION
    assert case["eval"] == {"evaluator": "exact_answer", "answer_type": "choice", "expected": "B"}
    assert case["description"].startswith("Based on the most recent 28 days")
    assert case["tags"] == ["category:trend", "reasoning:data", "signal:single", "grounding:population"]
    assert case["title"].startswith("[trend] Based on")


def test_sample_takes_each_type_evenly(monkeypatch):
    monkeypatch.setattr(wq, "SAMPLE_PER_TYPE", 2)
    cases = [wq.to_case(_row(i, "a")) for i in range(6)] + [wq.to_case(_row(i, "b")) for i in range(6, 7)]
    picked = [c["id"] for c in wq.sample(cases)]
    assert picked == ["Pop_user_0_2024-01-01", "Pop_user_3_2024-01-01", "Pop_user_6_2024-01-01"]


def test_ingested_case_asks_without_the_data_as_the_account_holding_it():
    from generator.wearableqa.test_mirobody_records import ROW, STRUCTURED

    row = {**_row(1), "id": ROW["id"], "question": ROW["question"]}
    case = wq.ingested_case(row, STRUCTURED)
    plain = wq.to_case(row)
    assert case["id"] == plain["id"] and case["eval"] == plain["eval"] and case["tags"] == plain["tags"]
    sent = case["user"]["strict_inputs"][0]
    assert "Steps=8859" not in sent and "is RHR rising?" in sent and sent.endswith(wq.ANSWER_INSTRUCTION)
    target = case["user"]["target_overrides"]["mirobody"]
    assert target["as_of"] == "2024-05-16" and target["user_email"].startswith(f"wqa-{wq.BATCH}-")


def test_v2_says_a_cross_signal_metric_is_withheld_and_changes_nothing_else():
    from generator.wearableqa.test_mirobody_records import ROW, STRUCTURED

    cross = "Across this user's most recent 28-day window, what does the avg_stress_level trajectory most likely look like?"
    question = ROW["question"].replace(wq.stem(ROW["question"]), cross) if wq.stem(ROW["question"]) else ROW["question"]
    row = {**_row(1, "cross_signal_prediction"), "id": ROW["id"], "question": question}
    v1, v2 = wq.ingested_case(row, STRUCTURED), wq.ingested_case(row, STRUCTURED, v2=True)
    assert "avg_stress_level is deliberately withheld" in v2["user"]["strict_inputs"][0]
    assert "withheld" not in v1["user"]["strict_inputs"][0]
    assert v1["user"]["target_overrides"] == v2["user"]["target_overrides"] and v1["eval"] == v2["eval"]
    other = {**row, "category": "trend"}
    assert "withheld" not in wq.ingested_case(other, STRUCTURED, v2=True)["user"]["strict_inputs"][0]


def test_v2_glossary_names_each_field_the_prompt_uses():
    from generator.wearableqa.mirobody_records import glossary, sections

    parts = sections(
        "=== COHORT REFERENCE (population percentiles) ===\n  rhr: p10=49.2\n  sleep_efficiency: p10=0.87\n\n"
        "=== QUESTION ===\nHow do exercise_hours and steps move?\n\n=== OPTIONS ===\nA. up\nB. down"
    )
    text = glossary(parts)
    assert 'rhr = "Resting heart rate" (beats per minute)' in text
    assert 'exercise_hours = "Exercise duration" (hours)' in text
    assert 'sleep_efficiency = "Sleep efficiency" (a fraction of 1)' in text and 'steps = "Steps"' in text
    assert "hrv" not in text
    assert glossary(sections("=== QUESTION ===\nWhat is my risk?\n\n=== OPTIONS ===\nA. low")) == ""

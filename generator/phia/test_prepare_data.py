"""PHIA bank building, on a made-up source tree. Pure logic, no network.

    pytest generator/phia/test_prepare_data.py -v
"""

from __future__ import annotations

import json

import pytest

from generator.phia import prepare_data as pd_

SUMMARY = (
    "pseudo_id2,datetime,age,gender,weight_kg,steps,sleep_minutes,height_cm\n"
    "7,2023-10-01,43,Female,74,5820.81,571.75,149\n"
    "7,2023-10-03,43,Female,74,12124.82,496.77,149\n"
)
EXERCISE = (
    "pseudo_id2,date,duration,activityName,startTime,distance\n"
    "7,2023-10-04,21.33,Run,2023-10-04 16:39:00,2.1\n"
)


@pytest.fixture
def src(tmp_path, monkeypatch):
    monkeypatch.setattr(pd_, "PERSONAS", {"p": 7})
    (tmp_path / "synthetic_wearable_users").mkdir()
    (tmp_path / "data/auto_eval").mkdir(parents=True)
    (tmp_path / "synthetic_wearable_users/summary_df_7.csv").write_text(SUMMARY)
    (tmp_path / "synthetic_wearable_users/exercise_df_7.csv").write_text(EXERCISE)
    (tmp_path / "data/auto_eval/p_final_v2.csv").write_text(
        "question,label,code\n"
        "How far did I run yesterday?,0.0,x\n"
        "What was my longest workout?,Run,x\n"
        "How many steps in the last 7 days?,17945.63,x\n"
    )
    rows = tmp_path / "verified_rows.json"
    rows.write_text(json.dumps({"p": {"user": 7, "rows": [0, 1]}}))
    monkeypatch.setattr(pd_, "VERIFIED_ROWS", rows)
    return tmp_path


def test_only_verified_rows_become_cases(src):
    cases = pd_.build_cases(src)
    assert [c["id"] for c in cases] == ["phia_u7_q0000", "phia_u7_q0001"]
    assert [c["eval"]["answer_type"] for c in cases] == ["number", "text"]
    assert cases[0]["eval"] == {"evaluator": "exact_answer", "answer_type": "number", "expected": "0.0"}


def test_prompt_states_today_and_carries_both_tables(src):
    prompt = pd_.build_cases(src)[0]["user"]["strict_inputs"][0]
    # today is the last date anywhere in the record: the workout on 10-04, after the last summary row
    assert "The data ends on 2023-10-04" in prompt
    assert '"yesterday" as 2023-10-03' in prompt and "2023-09-28 to 2023-10-04" in prompt
    assert "age 43, gender Female, height 149 cm, weight 74 kg" in prompt
    # profile columns and the pseudonymous id are not repeated in the tables
    assert "datetime,steps,sleep_minutes\n2023-10-01,5820.81,571.75" in prompt
    assert "pseudo_id2" not in prompt
    assert "date,duration,activityName,startTime,distance\n2023-10-04,21.33,Run" in prompt
    assert prompt.rstrip().endswith('or the activity name if the question asks for one.')
    assert "Question: How far did I run yesterday?" in prompt


def test_sample_spreads_evenly_and_is_stable(monkeypatch):
    monkeypatch.setattr(pd_, "PERSONAS", {"a": 1, "b": 2})
    monkeypatch.setattr(pd_, "SAMPLE_PER_USER", 3)
    cases = [{"id": f"{u}-{i}", "tags": [f"user:{u}"]} for u in (1, 2) for i in range(9)]
    assert [c["id"] for c in pd_.sample(cases)] == ["1-0", "1-3", "1-6", "2-0", "2-3", "2-6"]


def test_every_pinned_file_is_one_the_bank_reads():
    users = pd_.PERSONAS.values()
    wanted = {f"data/auto_eval/{p}_final_v2.csv" for p in pd_.PERSONAS} | {
        f"synthetic_wearable_users/{kind}_df_{u}.csv" for u in users for kind in ("summary", "exercise")
    }
    assert set(pd_.FILES) == wanted


def test_verified_rows_cover_the_published_counts():
    rows = json.loads(pd_.VERIFIED_ROWS.read_text())
    assert {p: len(v["rows"]) for p, v in rows.items()} == {
        "health_behavior": 681, "sedentary_sleeper": 645, "inactive_insomniacs": 730, "active_achiver": 653,
    }
    assert all(v["user"] == pd_.PERSONAS[p] for p, v in rows.items())


def test_ingested_case_asks_the_question_alone_as_the_users_account_on_its_day(src):
    ctx = pd_.contexts(src)
    assert ctx[7]["today"] == "2023-10-04"  # the last date of either table
    banks = pd_.banks(pd_.build_cases(src), ctx)
    plain, moved = banks[pd_.FULL][0], banks[pd_.INGESTED_FULL][0]
    assert moved["id"] == plain["id"] and moved["eval"] == plain["eval"]
    sent = moved["user"]["strict_inputs"][0]
    assert sent.startswith("How far did I run yesterday?\n\n") and "```csv" not in sent and "ANSWER:" in sent
    assert moved["user"]["target_overrides"] == {
        "mirobody": {"user_email": f"phia-{pd_.BATCH}-u7@mirobody-eval.test", "as_of": "2023-10-04"}
    }
    assert [c["id"] for c in banks[pd_.INGESTED_SAMPLE]] == [c["id"] for c in banks[pd_.SAMPLE]]


def test_answer_unit_is_the_aggregated_columns():
    assert pd_.answer_unit("summary.during('last 7 days')['sleep_minutes'].max()") == "min"
    assert pd_.answer_unit("exercise.query('activityName == \"Run\"')['distance'][:3].sum()") == "mi"
    assert pd_.answer_unit("exercise['duration'][-1]") == "min"
    assert pd_.answer_unit("exercise['elevationGain'].mean()") == "m"
    assert pd_.answer_unit("summary['steps'].sum()") is None
    assert pd_.answer_unit("summary['datetime'].drop_duplicates().count()") is None
    assert pd_.answer_unit("exercise.query('activityName == \"Run\"')['duration'].count()") is None


def test_v2_grades_equivalents_and_states_units_and_zero(src, monkeypatch):
    (src / "data/auto_eval/p_final_v2.csv").write_text(
        "question,label,code\n"
        "How long did I sleep at most?,571.75,summary['sleep_minutes'].max()\n"
        "What was my longest workout?,Run,x\n"
    )
    banks = pd_.banks(pd_.build_cases(src), pd_.contexts(src))
    # v1 grades as it always did: no unit, no equivalents
    assert banks[pd_.FULL][0]["eval"] == {"evaluator": "exact_answer", "answer_type": "number", "expected": "571.75"}
    assert banks[pd_.INGESTED_FULL][0]["eval"] == banks[pd_.FULL][0]["eval"]
    v2 = banks[pd_.FULL_V2][0]["eval"]
    assert v2 == {**banks[pd_.FULL][0]["eval"], "unit": "min", "equivalent": True}
    assert banks[pd_.FULL_V2][1]["eval"]["equivalent"] is True and "unit" not in banks[pd_.FULL_V2][1]["eval"]
    # the baseline prompt is unchanged in v2
    assert banks[pd_.FULL_V2][0]["user"] == banks[pd_.FULL][0]["user"]
    moved = banks[pd_.INGESTED_FULL_V2][0]
    sent = moved["user"]["strict_inputs"][0]
    assert "in minutes" in sent and "the answer is 0" in sent
    assert moved["user"]["target_overrides"] == banks[pd_.INGESTED_FULL][0]["user"]["target_overrides"]
    code = banks[pd_.CODE_FULL_V2][0]
    assert "```csv" not in code["user"]["strict_inputs"][0]
    assert code["user"]["target_overrides"]["llm_api"]["tool_context"] == {"user": 7}
    assert set(banks) == set(pd_.ALL)

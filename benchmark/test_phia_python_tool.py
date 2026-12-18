"""phia/python: the code tier's tool runs pandas over one user's tables, isolated.

    pytest benchmark/test_phia_python_tool.py -v
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from generator.phia import prepare_data as pd_

_spec = importlib.util.spec_from_file_location("phia_python_tool", Path(__file__).parent / "data/phia/tools/python.py")
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)

SUMMARY = "pseudo_id2,datetime,age,gender,sleep_minutes,bed_time,wake_up_time\n" \
    "7,2023-10-01,43,Female,571.75,2023-10-01 23:00:00,2023-10-02 07:00:00\n" \
    "7,2023-10-02,43,Female,496.77,2023-10-02 23:10:00,2023-10-03 07:10:00\n"
EXERCISE = "pseudo_id2,date,duration,activityName,startTime,endTime,distance\n" \
    "7,2023-10-02,21.33,Run,2023-10-02 16:39:00,2023-10-02 17:00:00,2.1\n"


@pytest.fixture
def user(tmp_path, monkeypatch):
    d = tmp_path / "synthetic_wearable_users"
    d.mkdir()
    (d / "summary_df_7.csv").write_text(SUMMARY)
    (d / "exercise_df_7.csv").write_text(EXERCISE)
    monkeypatch.setattr(tool, "source_dir", lambda: tmp_path)
    return 7


def test_tables_are_loaded_and_the_last_expression_is_printed(user):
    out = tool.run_python("print(len(summary))\nsummary['sleep_minutes'].sum()", user)
    assert out.split() == ["2", "1068.52"]
    assert "age" not in tool.run_python("list(summary.columns)", user)      # profile is in the prompt
    assert tool.run_python("exercise['startTime'].dt.hour.iloc[0]", user).strip() == "16"


def test_errors_come_back_as_text_and_secrets_stay_out(user, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    assert "ZeroDivisionError" in tool.run_python("1/0", user)
    assert "sk-secret" not in tool.run_python("import os; print(dict(os.environ))", user)
    assert tool.run_python("x = 1", user).startswith("(no output")


def test_get_tools_binds_the_user(user):
    (t,) = tool.get_tools(user=user)
    assert t.name == "run_python" and t.invoke({"code": "exercise['distance'].sum()"}).strip() == "2.1"
    with pytest.raises(FileNotFoundError):
        tool.get_tools(user=999)


def test_code_bank_case_names_the_tool_and_holds_no_rows(monkeypatch):
    ctx = {"today": "2023-10-04", "yesterday": "2023-10-03", "week_start": "2023-09-28", "age": "43",
           "gender": "Female", "height_cm": "149", "weight_kg": "74", "summary": "rows", "exercise": "rows",
           "summary_columns": "datetime, steps", "exercise_columns": "date, duration"}
    case = {"id": "q", "description": "How far did I run?", "eval": {"evaluator": "exact_answer"}, "tags": []}
    out = pd_.coded(case, 7, ctx)
    sent = out["user"]["strict_inputs"][0]
    assert "rows" not in sent and "datetime, steps" in sent and "run_python" in sent
    assert out["user"]["target_overrides"] == {"llm_api": {"tool_group": "phia/python", "tool_context": {"user": 7}}}

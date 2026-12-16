"""verify_labels.as_asked: the reference code's threshold test made to say what the question says. Pure logic.

    pytest generator/phia/test_verify_labels.py -v
"""

from __future__ import annotations

import pytest

from generator.phia.verify_labels import as_asked

COUNT = "daily_metrics.query('{t}').during('last 7 days')['datetime'].drop_duplicates().count()"


@pytest.mark.parametrize(
    ("question", "test", "want"),
    [
        # comparison reversed in the published code
        ("How many days did I sleep hours less than 2 last 7 days", "sleep_minutes > 2*60", "sleep_minutes < 2*60"),
        # total sleep tested where the question names a stage
        ("How many days did I have more than 376 minutes of light sleep", "sleep_minutes > 376",
         "light_sleep_minutes > 376"),
        ("How many days was my REM sleep percent at least 30", "sleep_minutes >= 30", "rem_sleep_percent >= 30"),
        ("How many days was my awake percent more than 14", "awake_percent > 14", "awake_percent > 14"),
        # boundary: "less than or equal to" is <=, not <
        ("How many days did I sleep less than or equal to 130 minutes", "sleep_minutes < 130", "sleep_minutes <= 130"),
        # already as asked: unchanged
        ("How many days did I sleep hours greater than or equal to 7", "sleep_minutes >= 7*60", "sleep_minutes >= 7*60"),
    ],
)
def test_threshold_follows_the_question(question, test, want):
    assert as_asked(question, COUNT.format(t=test)) == COUNT.format(t=want)


def test_code_without_exactly_one_threshold_is_left_alone():
    code = "exercise_entries.query('activityName == \"Run\"')['distance'].max()"
    assert as_asked("What is my furthest run less than 3 miles", code) == code
    two = "daily_metrics.query('sleep_minutes > 60 and steps < 500')['steps'].sum()"
    assert as_asked("Steps on days I slept less than 1 hour", two) == two

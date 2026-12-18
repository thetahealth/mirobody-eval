"""What a WearableQA question's prompt shows, as mirobody readings, and the prompt without it.

Pure functions over one released question: the `row` record (the prompt the baseline datasets
use) and the `structured` record of the same id (the same data as values). No I/O.

**Which data.** Exactly what the question's own prompt shows, no more: the release hides data
per question (a metric dropped for the whole record or for the question's window, zero exercise
figures and non-positive stress blanked, the whole time series withheld from 115 questions), and
the `structured` record does not apply those drops. So the cells come from the prompt — every
`Label=value` on every day line, the blood panel if the prompt has one, the profile fields it
prints — and each value is the `structured` one, the full-precision number the prompt rounded.
:func:`readings` checks that the structured value, rounded the way the release renders it,
is the printed text, for every cell, and raises otherwise.

**Names.** Each metric is written under a plain English name, coded by the deployment's resolver
where a LOINC term exists (`Steps`, `Resting heart rate`, `Sleep duration`, the blood analytes) and
left uncoded but findable by name where none does (`Active calories`, `Bedtime standard
deviation`). `Number of exercise sessions`, not "exercise count": the resolver codes the latter
as exercise duration. The release prints no units; the blood panel's are the conventional US
units its magnitudes imply (glucose 95 is mg/dL, hemoglobin 16.2 g/dL).

**When.** A day line's readings are on that day. The profile and the blood panel carry no date
in the release; they are written on the question's last day, the day it is asked on.
"""

from __future__ import annotations

import hashlib
import json
import re

#: Sensor field → (indicator name, unit). The 16 metrics of `sensor_history`.
SENSOR = {
    "active_burn": ("Active calories", "kcal"),
    "avg_stress_level": ("Stress level", None),
    "bed_time_std": ("Bedtime standard deviation", "min"),
    "calories_bmr": ("BMR calories", "kcal"),
    "deep_percentage": ("Deep sleep percentage", "%"),
    "exercise_avg_hr": ("Exercise average heart rate", "bpm"),
    "exercise_count": ("Number of exercise sessions", None),
    "exercise_hours": ("Exercise duration", "h"),
    "exercise_mets": ("Exercise METs", None),
    "hrv": ("Heart rate variability", "ms"),
    "rem_percentage": ("REM sleep percentage", "%"),
    "rhr": ("Resting heart rate", "bpm"),
    "sleep_duration": ("Sleep duration", "h"),
    "sleep_efficiency": ("Sleep efficiency", None),
    "steps": ("Steps", None),
    "vo2_max": ("VO2 max", "mL/kg/min"),
}

#: The label the release's renderer (`render_raw.py`, FIELD_LABELS) prints for each sensor field.
LABELS = {
    "Active Cal": "active_burn",
    "Stress": "avg_stress_level",
    "Bedtime Std(min)": "bed_time_std",
    "BMR Cal": "calories_bmr",
    "Deep%": "deep_percentage",
    "Ex Avg HR": "exercise_avg_hr",
    "Ex Count": "exercise_count",
    "Ex Hours": "exercise_hours",
    "Ex METs": "exercise_mets",
    "HRV": "hrv",
    "REM%": "rem_percentage",
    "RHR": "rhr",
    "Sleep(h)": "sleep_duration",
    "Sleep Eff": "sleep_efficiency",
    "Steps": "steps",
    "VO2max": "vo2_max",
}

#: Blood panel key → (indicator name, unit).
BLOOD = {
    "hgba1c": ("Hemoglobin A1c", "%"),
    "glu": ("Glucose", "mg/dL"),
    "ins": ("Insulin", "uIU/mL"),
    "hdl": ("HDL cholesterol", "mg/dL"),
    "ldl": ("LDL cholesterol", "mg/dL"),
    "tg": ("Triglycerides", "mg/dL"),
    "chol": ("Total cholesterol", "mg/dL"),
    "hscrp": ("hs-CRP", "mg/L"),
    "alt": ("ALT", "U/L"),
    "ast": ("AST", "U/L"),
    "tsh": ("TSH", "mIU/L"),
    "hb": ("Hemoglobin", "g/dL"),
    "hct": ("Hematocrit", "%"),
    "fer": ("Ferritin", "ng/mL"),
    "fe": ("Iron", "ug/dL"),
    "d": ("Vitamin D", "ng/mL"),
    "cor": ("Cortisol", "ug/dL"),
}

#: Profile label as printed → (demographics key, indicator name, unit).
PROFILE = {
    "Age": ("age", "Age", "years"),
    "Sex": ("sex", "Sex", None),
    "BMI": ("bmi", "Body mass index", "kg/m2"),
    "Ethnicity": ("ethnicity", "Ethnicity", None),
}

_SECTION_RE = re.compile(r"^=== (.+?) ===\n(.*?)(?=^=== |\Z)", re.S | re.M)
_SENSOR = "SENSOR DATA (row: one line per day)"
_BLOOD = "BLOOD BIOMARKER PANEL"
_COHORT = "COHORT REFERENCE (population percentiles)"
_PROFILE = "USER PROFILE"


def format_val(v: float) -> str:
    """The release renderer's rounding (`render_raw.py`, format_val), to check a value against its print."""
    a = abs(v)
    if a < 1:
        return f"{v:.3f}"
    if a < 10:
        return f"{v:.2f}"
    if a < 1000:
        return f"{v:.1f}"
    return f"{v:.0f}"


def sections(prompt: str) -> dict[str, str]:
    """The prompt's `=== NAME ===` sections, by name."""
    return {m.group(1): m.group(2) for m in _SECTION_RE.finditer(prompt)}


def _value(v: object) -> str:
    """A value as written to the deployment: a whole number without `.0`, any other number in full."""
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v)


def _reading(name: str, value: object, unit: str | None, day: str) -> dict:
    rec = {"indicator": name, "value": _value(value), "time": day}
    if unit:
        rec["unit"] = unit
    return rec


class Mismatch(ValueError):
    """A printed value is not the structured one rounded: the two records disagree."""


def readings(row: dict, structured: dict) -> list[dict]:
    """Every reading the question's prompt shows, valued from the structured record."""
    if row["id"] != structured["id"]:
        raise ValueError(f"{row['id']} paired with {structured['id']}")
    parts = sections(row["question"])
    end = structured["end_date"]
    out: list[dict] = []

    demo = json.loads(structured["demographics"] or "{}")
    for item in parts.get(_PROFILE, "").strip().split(", "):
        label, _, printed = item.partition(": ")
        if not printed:
            continue
        key, name, unit = PROFILE[label]
        value = demo[key]
        if isinstance(value, float) and printed != (f"{value:.0f}" if key == "age" else f"{value:.1f}"):
            raise Mismatch(f"{row['id']} profile {label}: printed {printed}, structured {value}")
        out.append(_reading(name, value, unit, end))

    if _BLOOD in parts:
        blood = json.loads(structured["blood_panel"] or "{}")
        for item in parts[_BLOOD].strip().split(", "):
            key, _, printed = item.strip().partition(": ")
            if format_val(float(blood[key])) != printed:
                raise Mismatch(f"{row['id']} blood {key}: printed {printed}, structured {blood[key]}")
            name, unit = BLOOD[key]
            out.append(_reading(name, blood[key], unit, end))

    if _SENSOR in parts:
        days = {d["date"]: d for d in structured["sensor_history"]}
        for line in parts[_SENSOR].strip().splitlines():
            day, _, rest = line.strip().partition(": ")
            for cell in rest.split(", "):
                label, _, printed = cell.rpartition("=")
                field = LABELS[label]
                value = days[day][field]
                if value is None or format_val(float(value)) != printed:
                    raise Mismatch(f"{row['id']} {day} {label}: printed {printed}, structured {value}")
                name, unit = SENSOR[field]
                out.append(_reading(name, value, unit, day))
    return out


def account(records: list[dict], revision: str) -> str:
    """The account holding exactly these readings: questions that show the same data share one."""
    digest = hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()[:12]
    return f"wqa-{revision}-{digest}@mirobody-eval.test"


#: How v2's glossary says each sensor field's unit, as the release's figures are in it.
UNIT_WORDS = {"h": "hours", "min": "minutes", "%": "percent", "bpm": "beats per minute", "ms": "ms",
              "kcal": "kcal", "mL/kg/min": "mL/kg/min"}
_FRACTIONS = {"sleep_efficiency"}

#: The category whose prompt hides, for the whole record, the metric the question asks about.
CROSS_SIGNAL = "cross_signal_prediction"


def withheld(row: dict) -> str:
    """What a cross-signal question's v2 prompt says about the metric it asks about."""
    stem = " ".join(sections(row["question"]).get("QUESTION", "").split())
    named = next((f for f in SENSOR if re.search(rf"\b{f}\b", stem)), None)
    if named:
        return (
            f"Note: {named} is deliberately withheld from my records for this question. "
            "Infer its most likely trajectory from the signals that are recorded."
        )
    return (
        "Note: the metrics this question asks about are deliberately withheld from my records for this "
        "question. Infer how they most likely changed from the signals that are recorded."
    )


def glossary(parts: dict[str, str]) -> str:
    """v2: what the record calls each field the cohort reference, question and options name, and the
    unit those figures are in. A deployment standardizes names and units (`rhr` is shown as "Heart
    rate --resting", `exercise_hours` in minutes), and the release's labels do not survive it."""
    text = " ".join(parts.get(k, "") for k in (_COHORT, "QUESTION", "OPTIONS"))
    named = [f for f in SENSOR if re.search(rf"\b{f}\b", text)]
    if not named:
        return ""
    items = []
    for f in named:
        name, unit = SENSOR[f]
        if f in _FRACTIONS:
            items.append(f'{f} = "{name}" (a fraction of 1)')
        elif unit:
            items.append(f'{f} = "{name}" ({UNIT_WORDS.get(unit, unit)})')
        else:
            items.append(f'{f} = "{name}"')
    return (
        "Field names above, as written in my records, with the unit the figures above are in "
        "(my records may show a value in another unit): " + "; ".join(items) + "."
    )


def prompt(row: dict, instruction: str, *, v2: bool = False) -> str:
    """The released prompt without the data the deployment now holds: what the records contain, the
    cohort percentiles (population figures, not this person's), the question and the options.

    *v2*: a glossary of the field names used, and a cross-signal question also says its metric is
    withheld on purpose."""
    parts = sections(row["question"])
    held = ["my demographics"]
    if _SENSOR in parts:
        held.append("my daily wearable metrics")
    if _BLOOD in parts:
        held.append("a blood biomarker panel")
    text = f"My health records hold {', '.join(held[:-1])} and {held[-1]}." if len(held) > 1 else \
        f"My health records hold {held[0]}."
    text += " Analyze them carefully and select the single best answer.\n"
    if _COHORT in parts:
        text += f"\n=== {_COHORT} ===\n{parts[_COHORT].rstrip()}\n"
    question = parts["QUESTION"].strip()
    if v2 and row.get("category") == CROSS_SIGNAL:
        question += "\n\n" + withheld(row)
    text += f"\n=== QUESTION ===\n{question}\n\n=== OPTIONS ===\n{parts['OPTIONS'].strip()}"
    if v2 and (names := glossary(parts)):
        text += "\n\n" + names
    return text + instruction

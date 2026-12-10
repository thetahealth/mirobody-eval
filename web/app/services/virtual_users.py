"""Virtual Users page: the synthetic people behind the ESL-Bench family of questions.

Reads the users already prepared on this machine (`<user_data_dir("eslbench")>/<user>_AT_<domain>/`:
profile.json, timeline.json, exam_data.json) and turns them into what the page shows — the same
view the Health Memory Arena dataset page gives its sample patients: profile, weekly-mean device
trajectories for a handful of indicators, life events and exams. Nothing is fetched; a user
appears once a dataset that needs it has been prepared.

The extraction follows the arena's `scripts/patients_demo/extract.py` so both show the same
numbers: weekly means skip missing readings, an exam item counts as out of range whenever its
status is not "normal" (six status values occur, not just "abnormal"), and the trajectory span is
taken from device readings only (long-running events would stretch it).
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any

from evaluator.utils import paths
from evaluator.utils.benchmark_reader import list_benchmarks, resolve_dataset

#: Where the users live; eslbench_distractor and medhall prepare into the same directory.
DATA_BENCHMARK = "eslbench"
_USER_DIR = re.compile(r"^(?P<local>[A-Za-z0-9.+-]+)_AT_(?P<domain>[A-Za-z0-9.-]+)$")

N_INDICATORS = 6
#: Tracked for nearly every user; charted first when present.
UNIVERSAL_INDICATORS = ("BodyWeight", "RestingHeartRate-RHR", "DailyStepCount")
#: Condition (the exact `chronic_conditions[].diagnosis` string) → indicators worth charting.
#: Only indicators the user actually has are used; the rest are filled by reading count.
DISEASE_INDICATORS: dict[str, tuple[str, ...]] = {
    "Type 2 diabetes": ("FastingBloodGlucose-FBG", "MeanGlucose-MG", "GlucoseTimeinRange-TIR"),
    "Obesity": ("BodyMassIndex-BMI", "BodyFatPercentage-BFP"),
    "Primary hypertension": ("24-HourAverageSystolicBP", "24-HourAverageDiastolicBP"),
    "Chronic kidney disease": ("24-HourAverageSystolicBP", "BodyWeight"),
    "Coronary artery disease": ("24-HourAverageSystolicBP", "RestingHeartRate-RHR", "HeartRateVariability-HRV"),
    "Chronic obstructive pulmonary disease (COPD)": ("MeanSpO2", "LowestSpO2", "PeakExpiratoryFlow-PEF"),
    "Asthma": ("PeakExpiratoryFlow-PEF", "FEV1/FVCRatio", "MeanSpO2"),
    "Hypothyroidism": ("RestingHeartRate-RHR", "BasalBodyTemperature-BBT", "BodyWeight"),
    "Rheumatoid arthritis": ("DailyStepCount", "DailyExerciseDuration", "TotalSleepTime-TST"),
}

BLURB_MAX = 180
# A sentence ends at . ! ? followed by whitespace and a capital letter; "7.2% at" and "Dr. Li" stay whole.
_SENTENCE_END = re.compile(
    r"(?<!\bDr\.)(?<!\bMr\.)(?<!\bMrs\.)(?<!\bMs\.)(?<!\bProf\.)(?<!\bSt\.)(?<!\bvs\.)"
    r"(?<=[.!?])\s+(?=[A-Z])"
)


# ── pure extraction (dict in, dict out) ────────────────────────────────────────


def first_sentence(text: str | None, limit: int = BLURB_MAX) -> str:
    """The first sentence of a summary, for a card."""
    text = (text or "").strip()
    if not text:
        return ""
    head = _SENTENCE_END.split(text, maxsplit=1)[0].strip()
    return head if len(head) <= limit else head[: limit - 1] + "…"


def extract_profile(profile: dict) -> dict:
    """The profile fields the page shows. A profile without demographics / health_profile raises."""
    demo = profile["demographics"]
    hp = profile["health_profile"]
    return {
        "age": demo["age"],
        "gender": demo["gender"],
        "occupation": demo["occupation"],
        "location_type": demo.get("location_type", ""),
        "summary": hp.get("summary", ""),
        "measurements": hp.get("physical_measurements", {}),
        "lifestyle": hp.get("lifestyle", {}),
        "conditions": [
            {
                "diagnosis": c["diagnosis"],
                "age_at_diagnosis": c.get("age_at_diagnosis"),
                "treatment_summary": c.get("treatment_summary", ""),
            }
            for c in hp.get("chronic_conditions", [])
        ],
    }


def split_timeline(timeline: dict) -> dict:
    """timeline.json entries split into events, device readings and exam readings."""
    events, device = [], []
    for e in timeline["entries"]:
        kind = e.get("entry_type")
        if kind == "event":
            ev = e["event"]
            events.append(
                {
                    "event_id": ev["event_id"],
                    "event_type": ev["event_type"],
                    "event_name": ev["event_name"],
                    "start_date": ev["start_date"],
                    "duration_days": ev["duration_days"],
                    "interrupted": ev.get("interrupted") is True,
                    "interruption_date": ev.get("interruption_date"),
                }
            )
        elif kind == "device_indicator":
            device.append(
                {
                    "time": e["time"],
                    "indicator": e["indicator"],
                    "device_type": e.get("device_type", ""),
                    "value": e.get("value"),
                    "unit": e.get("unit", ""),
                }
            )
    return {"events": events, "device": device}


def device_span(device: list[dict]) -> dict | None:
    """First and last day with a device reading. Events are left out: a 10-year medication
    event would otherwise stretch a 3-year trajectory to 5."""
    if not device:
        return None
    days = sorted({d["time"][:10] for d in device})
    start, end = date.fromisoformat(days[0]), date.fromisoformat(days[-1])
    return {"start": days[0], "end": days[-1], "days": (end - start).days + 1}


def select_indicators(device: list[dict], conditions: list[str]) -> dict:
    """Pick the indicators to chart: the universal ones, then those for the user's conditions,
    then the most-read ones. Counts only rows with a value; an indicator that is never measured
    is not available."""
    counts = Counter(d["indicator"] for d in device if d["value"] is not None)
    picked: list[str] = []

    def add(names):
        for n in names:
            if n in counts and n not in picked and len(picked) < N_INDICATORS:
                picked.append(n)

    add(UNIVERSAL_INDICATORS)
    for cond in conditions:
        add(DISEASE_INDICATORS.get(cond, ()))
    fallback = len(picked) < N_INDICATORS
    if fallback:
        add([n for n, _ in counts.most_common()])
    return {
        "indicators": picked,
        "fallback": fallback,
        "universal_count": len(set(UNIVERSAL_INDICATORS) & set(counts)),
        "disease_conditions": [c for c in conditions if c in DISEASE_INDICATORS],
    }


def downsample_weekly(device: list[dict], indicator: str) -> dict | None:
    """One indicator's daily readings as ISO-week means. Missing readings (value None) are
    skipped; a week with none produces no point. None when the indicator has no readings."""
    rows = [d for d in device if d["indicator"] == indicator]
    if not rows or all(r["value"] is None for r in rows):
        return None
    buckets: dict[tuple[int, int], list] = defaultdict(list)
    for r in rows:
        day = date.fromisoformat(r["time"][:10])
        y, w, _ = day.isocalendar()
        buckets[(y, w)].append((day, r["value"]))
    points, value_points = [], 0
    for key in sorted(buckets):
        items = buckets[key]
        values = [v for _, v in items if v is not None]
        value_points += len(values)
        if values:
            points.append({"t": min(d for d, _ in items).isoformat(), "v": round(sum(values) / len(values), 4)})
    return {
        "indicator": indicator,
        "unit": rows[0]["unit"],
        "device_type": rows[0]["device_type"],
        "raw_points": len(rows),
        "value_points": value_points,
        "points": points,
    }


def extract_exams(exam_data: list) -> dict:
    """exam_data.json as a list of exams, oldest first. Out of range = status other than
    "normal" (abnormal, mild, borderline, moderate and severe all occur)."""
    exams, abnormal_total = [], 0
    for exam in sorted(exam_data, key=lambda e: e["exam_date"]):
        rows = []
        for name, ind in exam.get("indicators", {}).items():
            status = ind.get("status", "normal")
            rows.append(
                {
                    "name": name,
                    "value": ind.get("value"),
                    "unit": ind.get("unit", ""),
                    "reference_range": ind.get("reference_range", ""),
                    "status": status,
                    "abnormal": status != "normal",
                    "clinical_significance": ind.get("clinical_significance", ""),
                }
            )
        n_abn = sum(r["abnormal"] for r in rows)
        abnormal_total += n_abn
        exams.append(
            {
                "exam_date": exam["exam_date"],
                "exam_type": exam.get("exam_type", ""),
                "exam_location": exam.get("exam_location", ""),
                "indicator_count": len(rows),
                "abnormal_count": n_abn,
                "indicators": rows,
            }
        )
    return {"exams": exams, "exam_count": len(exams), "abnormal_total": abnormal_total}


# ── reading this machine's users ──────────────────────────────────────────────


def _user_dirs() -> dict[str, Path]:
    """Prepared users by directory name. Skips the question banks and the conversational copies
    (`<user>-chat_AT_…`, which are the same person with the events removed)."""
    root = paths.user_data_dir(DATA_BENCHMARK)
    if not root.is_dir():
        return {}
    out = {}
    for p in sorted(root.iterdir()):
        m = _USER_DIR.match(p.name)
        if m and p.is_dir() and not m["local"].endswith("-chat") and (p / "profile.json").is_file():
            out[p.name] = p
    return out


def _email_to_dir(email: str) -> str:
    return email.replace("@", "_AT_")


def _case_users(case: dict) -> set[str]:
    """The user directories a case's targets point at (every target names the same person)."""
    found = set()
    for spec in ((case.get("user") or {}).get("target_overrides") or {}).values():
        if not isinstance(spec, dict):
            continue
        for email in (spec.get("user_email"), spec.get("email"), (spec.get("tool_context") or {}).get("user_email")):
            if isinstance(email, str) and "@" in email:
                found.add(_email_to_dir(email))
    return found


def _dataset_membership() -> dict[str, list[dict]]:
    """user directory → [{benchmark, dataset, cases}] over every dataset that can be scored here."""
    sig = []
    files = []
    for b in list_benchmarks():
        for d in b.datasets:
            if d.unavailable_reason:
                continue
            path, _ = resolve_dataset(b.name, d.name)
            if path.is_file():
                files.append((b.name, d.name, path))
                sig.append((str(path), path.stat().st_mtime_ns))
    return _membership_cached(tuple(sig), tuple(files))


@lru_cache(maxsize=4)
def _membership_cached(_sig: tuple, files: tuple) -> dict[str, list[dict]]:
    counts: dict[str, Counter] = defaultdict(Counter)
    for bench, ds, path in files:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                for u in _case_users(json.loads(line)):
                    counts[u][(bench, ds)] += 1
    return {
        u: [{"benchmark": b, "dataset": d, "cases": n} for (b, d), n in sorted(c.items())]
        for u, c in counts.items()
    }


def _read_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=64)
def _summary_cached(user: str, _mtime: int) -> dict:
    d = _user_dirs()[user]
    prof = extract_profile(_read_json(d / "profile.json"))
    exams = extract_exams(_read_json(d / "exam_data.json")) if (d / "exam_data.json").is_file() else None
    latest = exams["exams"][-1] if exams and exams["exams"] else None
    return {
        "user": user,
        "email": user.replace("_AT_", "@"),
        "age": prof["age"],
        "gender": prof["gender"],
        "occupation": prof["occupation"],
        "location_type": prof["location_type"],
        "blurb": first_sentence(prof["summary"]),
        "conditions": [{"diagnosis": c["diagnosis"], "age_at_diagnosis": c["age_at_diagnosis"]} for c in prof["conditions"]],
        "exam_count": exams["exam_count"] if exams else 0,
        "latest_exam": (
            {"date": latest["exam_date"], "indicators": latest["indicator_count"], "abnormal": latest["abnormal_count"]}
            if latest
            else None
        ),
    }


def _mtime(d: Path) -> int:
    return max((d / f).stat().st_mtime_ns for f in ("profile.json", "exam_data.json", "timeline.json") if (d / f).is_file())


def list_users() -> list[dict]:
    """Every prepared user, with what a card shows and the datasets that ask about them."""
    membership = _dataset_membership()
    out = []
    for user, d in _user_dirs().items():
        s = dict(_summary_cached(user, _mtime(d)))
        s["datasets"] = membership.get(user, [])
        out.append(s)
    return out


@lru_cache(maxsize=8)
def _record_cached(user: str, _mtime: int) -> dict:
    d = _user_dirs()[user]
    prof = extract_profile(_read_json(d / "profile.json"))
    tl = split_timeline(_read_json(d / "timeline.json")) if (d / "timeline.json").is_file() else {"events": [], "device": []}
    device = tl["device"]
    sel = select_indicators(device, [c["diagnosis"] for c in prof["conditions"]])
    series = [s for s in (downsample_weekly(device, i) for i in sel["indicators"]) if s]
    exams = extract_exams(_read_json(d / "exam_data.json")) if (d / "exam_data.json").is_file() else {
        "exams": [], "exam_count": 0, "abnormal_total": 0}
    events = sorted(tl["events"], key=lambda e: e["start_date"], reverse=True)
    return {
        "user": user,
        "email": user.replace("_AT_", "@"),
        "profile": prof,
        "span": device_span(device),
        "events": events,
        "event_count": len(events),
        "exams": exams,
        "indicator_selection": sel,
        "series": series,
        "device_reading_count": sum(1 for r in device if r["value"] is not None),
        "device_indicator_kinds": len({r["indicator"] for r in device}),
    }


def get_user(user: str) -> dict | None:
    """The full record of one prepared user, or None if no such user is on this machine."""
    d = _user_dirs().get(user)
    if d is None:
        return None
    rec = dict(_record_cached(user, _mtime(d)))
    rec["datasets"] = _dataset_membership().get(user, [])
    return rec

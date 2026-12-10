"""Print a MedTEMPO run the way Health Memory Arena reports it.

    uv run python -m generator.medtempo.summarize benchmark/report/medtempo/<report>.json

Each reading is the mean over the items where it has a value, × 100; there is no total score. A
failed run counts 0 in medication F1 and the valid-answer rate and is left out of the other three
(they cannot be computed on it); an item where a reading does not apply (empty denominator) is
left out of that reading. Ungraded cases (no truth on disk, a crash) are listed, not counted.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

READINGS = (
    ("med_f1", "Medication F1"),
    ("semr", "Stale-evidence avoidance (1 - SEMR)"),
    ("overstop", "Over-stopping avoidance"),
    ("stop_recall", "Stop recall"),
    ("failure", "Valid-answer rate"),
)


def summarize(report: dict) -> tuple[dict[str, tuple[float | None, int]], list[str]]:
    values: dict[str, list[float]] = {k: [] for k, _ in READINGS}
    ungraded = []
    for case in report["cases"]:
        detail = ((case.get("eval") or {}).get("trace") or {}).get("eval_detail") or {}
        metrics = detail.get("metrics")
        if case["eval"]["result"] == "error" or metrics is None:
            ungraded.append(case["id"])
            continue
        for k in values:
            if metrics.get(k) is not None:
                values[k].append(metrics[k])
    out = {k: ((100 * sum(v) / len(v)) if v else None, len(v)) for k, v in values.items()}
    return out, ungraded


def main() -> None:
    report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out, ungraded = summarize(report)
    for key, label in READINGS:
        mean, n = out[key]
        print(f"  {label:38s} {'—' if mean is None else f'{mean:5.1f}'}   ({n} items)")
    if ungraded:
        print(f"  ungraded: {len(ungraded)} — {', '.join(ungraded[:5])}{' …' if len(ungraded) > 5 else ''}")


if __name__ == "__main__":
    main()

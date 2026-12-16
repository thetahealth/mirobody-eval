"""WearableQA: fetch the released benchmark and build the question bank.

    uv run python -m generator.wearableqa.prepare_data

WearableQA ("A Benchmark for Health Reasoning over Real-World Wearable Data", Lee et al., Meta,
arXiv:2609.05405) is 4,084 ten-option multiple-choice questions over the wearable time series,
blood biomarkers and demographics of 200 real users. Each question's prompt already carries the
user's data, flattened to text. The data is CC BY-NC 4.0 with additional terms (below), so it is
not vendored here: this script downloads the `row` rendering — the one the released
`WearableQA.jsonl` uses — from the Hugging Face dataset at a pinned revision, checks its sha256,
and writes the bank to `<user_data_dir>/_banks/<revision>/`, where the Web UI and the runner find it.

Each prompt is used unchanged, with one sentence appended asking for the letter on a final
`ANSWER:` line; the released prompt says only "select the single best answer", and the paper
scores a reply by its letter, counting a reply with no parseable letter as wrong.

Datasets:
    full-20260903        4,084 questions
    sample160-20260903     160 questions, 10 of each of the 16 question types, spread evenly

Prompts are long (median about 86k characters, max about 124k): a model needs roughly a 40k-token
context, and a full run sends on the order of 100M input tokens.

License: CC BY-NC 4.0, plus WearableQA's terms — no re-identification or attempted
re-identification; no use in connection with clinical, diagnostic or treatment decisions; no use
that is discriminatory, harmful or misleading with respect to health outcomes; research and
benchmarking only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

from evaluator.utils import paths

BENCHMARK = "wearableqa"
HF_REPO = "facebook/WearableQA"
REVISION = "38ddf7fd0efbe9ce6da66e75b560a33c50dc6721"
BATCH = REVISION[:7]
PARQUET = "data/row/test-00000-of-00001.parquet"
PARQUET_SHA256 = "43b0bca6d40db3ec7d4e45bb2b7308753806a07e3dd8043c1a66c37009ec3876"
RELEASE_DATE = "20260903"  # the Hugging Face revision's date
N_QUESTIONS = 4084

FULL = f"full-{RELEASE_DATE}"
SAMPLE = f"sample160-{RELEASE_DATE}"
SAMPLE_PER_TYPE = 10

ANSWER_INSTRUCTION = (
    "\n\nAnswer with the letter of the single best option. "
    'End your reply with one line "ANSWER: <letter>".'
)

_STEM_RE = re.compile(r"=== QUESTION ===\n(.*?)\n+=== OPTIONS ===", re.S)


def bank_dir() -> Path:
    return paths.user_data_dir(BENCHMARK) / paths.BANKS_DIRNAME / BATCH


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch() -> Path:
    """The `row` parquet at REVISION, refused unless its sha256 is the pinned one."""
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(repo_id=HF_REPO, repo_type="dataset", filename=PARQUET, revision=REVISION))
    got = _sha256(path)
    if got != PARQUET_SHA256:
        raise SystemExit(f"[wearableqa] {PARQUET}: sha256 {got} is not the pinned {PARQUET_SHA256}; refusing it")
    print(f"[wearableqa] {HF_REPO}@{BATCH} {PARQUET} verified")
    return path


def read_rows(parquet: Path) -> list[dict]:
    import pyarrow.parquet as pq

    rows = pq.read_table(parquet).to_pylist()
    if len(rows) != N_QUESTIONS:
        raise SystemExit(f"[wearableqa] expected {N_QUESTIONS} questions, the file has {len(rows)}")
    return rows


def stem(prompt: str) -> str:
    """The question stem, between the QUESTION and OPTIONS headers of the released prompt."""
    m = _STEM_RE.search(prompt)
    return " ".join(m.group(1).split()) if m else ""


def to_case(row: dict) -> dict:
    question = stem(row["question"])
    return {
        "id": row["id"],
        "title": f"[{row['category']}] {question}"[:120],
        "description": question,
        "user": {"type": "manual", "strict_inputs": [row["question"] + ANSWER_INSTRUCTION]},
        "eval": {"evaluator": "exact_answer", "answer_type": "choice", "expected": row["answer"]},
        "tags": [
            f"category:{row['category']}",
            f"reasoning:{row['reasoning_group']}",
            f"signal:{row['signal']}",
            f"grounding:{row['grounding']}",
        ],
    }


def sample(cases: list[dict]) -> list[dict]:
    """SAMPLE_PER_TYPE questions of each type, spread evenly over that type in file order."""
    by_type: dict[str, list[dict]] = defaultdict(list)
    for c in cases:
        by_type[c["tags"][0]].append(c)
    out: list[dict] = []
    for _, mine in sorted(by_type.items()):
        step = len(mine) / SAMPLE_PER_TYPE
        out.extend(mine[int(i * step)] for i in range(min(SAMPLE_PER_TYPE, len(mine))))
    return out


def write_banks(cases: list[dict]) -> None:
    bank_dir().mkdir(parents=True, exist_ok=True)
    for name, rows in ((FULL, cases), (SAMPLE, sample(cases))):
        path = bank_dir() / f"{name}.jsonl"
        tmp = path.with_suffix(".jsonl.tmp")
        with tmp.open("w", encoding="utf-8") as f:
            for c in rows:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        tmp.replace(path)
        print(f"[wearableqa] {name}: {len(rows)} questions -> {path}")


def ready() -> bool:
    return all((bank_dir() / f"{name}.jsonl").is_file() for name in (FULL, SAMPLE))


def missing_users(benchmark: str, dataset: str) -> list[str]:
    """Web UI hook: what a run still needs (the whole bank, or nothing)."""
    return [] if ready() else [f"{HF_REPO}@{BATCH}"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", help="accepted for the Web UI; one fetch builds every dataset")
    ap.add_argument("--benchmark", default=BENCHMARK)
    ap.add_argument("--banks-only", action="store_true", help="same as no flag: the bank is all there is")
    ap.add_argument("--force", action="store_true", help="download and rebuild even if present")
    args = ap.parse_args()
    if ready() and not args.force:
        print(f"[wearableqa] bank already prepared in {bank_dir()}")
        return
    write_banks([to_case(r) for r in read_rows(fetch())])


if __name__ == "__main__":
    main()

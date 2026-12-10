"""MedHall-Bench data preparation: the synthetic users the contextual questions query.

The question files ship in benchmark/data/medhall/. 37 of the 112 questions in full-20260420 ask
about the user's own records and give the llm_api target the `eslbench/retrieve` tools; those
tools read users from benchmark/data/eslbench/.data/, so the 20 MedHall users (user110–user129,
batch 202604 of mirobody/MedHall-Bench) are downloaded there and given a user.duckdb the same way
ESL-Bench users are.

    uv run python -m generator.medhall.prepare_data --dataset full-20260420
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from generator.eslbench.prepare_data import DATA_DIR, create_user_duckdb, dataset_users

HF_REPO = "mirobody/MedHall-Bench"
BATCH = "202604"   # the batch whose answers are published; later batches stay closed while current
BENCH_DIR = Path(__file__).resolve().parents[2] / "benchmark" / "data" / "medhall"


def _user_ready(user_dir: Path) -> bool:
    return (user_dir / "profile.json").is_file() and (user_dir / "user.duckdb").is_file()


def missing_users(benchmark: str, dataset: str) -> list[str]:
    """Users *dataset* needs that are not on disk yet (local check only; the Web UI calls this)."""
    path = BENCH_DIR / f"{dataset}.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"no such dataset: {benchmark}/{dataset}")
    return sorted(u for u in dataset_users(path) if not _user_ready(DATA_DIR / u))


def fetch(users: list[str], *, force: bool = False) -> None:
    from huggingface_hub import snapshot_download

    if not users:
        print("[medhall] every user is already prepared")
        return
    print(f"[medhall] batch {BATCH}: downloading {len(users)} users from {HF_REPO} ...")
    snap = Path(snapshot_download(
        repo_id=HF_REPO, repo_type="dataset", allow_patterns=[f"data/{BATCH}/{u}/*.json" for u in users],
    ))
    for u in users:
        src = snap / "data" / BATCH / u
        if not src.is_dir():
            raise SystemExit(f"[medhall] {u} is not in {HF_REPO} batch {BATCH}")
        dst = DATA_DIR / u
        dst.mkdir(parents=True, exist_ok=True)
        for f in src.glob("*.json"):
            shutil.copy2(f, dst / f.name)
        create_user_duckdb(dst, force=True)
        print(f"[medhall] prepared {dst}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="full-20260420", help="prepare the users this dataset needs")
    ap.add_argument("--benchmark", default="medhall")
    ap.add_argument("--banks-only", action="store_true",
                    help="nothing to sync: the question files ship with the repository")
    ap.add_argument("--force", action="store_true", help="download and rebuild even if present")
    args = ap.parse_args()
    if args.banks_only:
        return
    users = sorted(dataset_users(BENCH_DIR / f"{args.dataset}.jsonl"))
    fetch(users if args.force else missing_users(args.benchmark, args.dataset), force=args.force)


if __name__ == "__main__":
    main()

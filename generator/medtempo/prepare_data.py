"""MedTEMPO-Bench data preparation: the question bank, its truth and the ingredient lexicon.

    uv run python -m generator.medtempo.prepare_data                 # from mirobody/MedTEMPO-Bench
    uv run python -m generator.medtempo.prepare_data --from-dir DIR  # from a local release package

Fetches batch 202610 (`synth_core200_v2n`: 200 items, about 50 MB) into
benchmark/data/medtempo/.data/:

    synth_core200_v2n/{cohort_synth_core200_v2n.json, MANIFEST.json, units/, presentation/, gold/}
    rxnorm_ingredients.json

Every file is checked against the sha256 in the bank's MANIFEST.json before it is used, so a
bank that differs from the one the leaderboard was scored on is refused rather than run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from evaluator.vendor.medtempo.paths import DATA_DIR

HF_REPO = "mirobody/MedTEMPO-Bench"
BATCH = "202610"
BANK = "synth_core200_v2n"
LEXICON = "rxnorm_ingredients.json"
#: lexicon_sha256 recorded in every leaderboard run's manifest
LEXICON_SHA256 = "65a179ca56444b3fd990001617498b9a8a20a7b7dcd4b5f1b90f0121846d7c45"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(bank_dir: Path, lexicon: Path) -> int:
    manifest = json.loads((bank_dir / "MANIFEST.json").read_text(encoding="utf-8"))
    bad = [f["path"] for f in manifest["files"]
           if not (bank_dir / f["path"]).is_file() or _sha256(bank_dir / f["path"]) != f["sha256"]]
    if bad:
        raise SystemExit(f"[medtempo] {len(bad)} bank files missing or not as published, e.g. {bad[:3]}")
    if _sha256(lexicon) != LEXICON_SHA256:
        raise SystemExit(f"[medtempo] {lexicon} is not the lexicon the leaderboard was scored with")
    return len(manifest["files"])


def ready() -> bool:
    return (DATA_DIR / BANK / "MANIFEST.json").is_file() and (DATA_DIR / LEXICON).is_file()


def missing_users(benchmark: str, dataset: str) -> list[str]:
    """Web UI hook: what a run still needs (the whole bank, or nothing)."""
    return [] if ready() else [BANK]


def fetch(from_dir: Path | None) -> None:
    if from_dir is None:
        from huggingface_hub import snapshot_download

        snap = Path(snapshot_download(repo_id=HF_REPO, repo_type="dataset",
                                      allow_patterns=[f"data/{BATCH}/{BANK}/**", f"data/{BATCH}/{LEXICON}"]))
        src_bank, src_lex = snap / "data" / BATCH / BANK, snap / "data" / BATCH / LEXICON
    else:
        src_bank, src_lex = from_dir / BANK, from_dir / LEXICON
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if (DATA_DIR / BANK).exists():
        shutil.rmtree(DATA_DIR / BANK)
    shutil.copytree(src_bank, DATA_DIR / BANK)
    shutil.copy2(src_lex, DATA_DIR / LEXICON)
    n = verify(DATA_DIR / BANK, DATA_DIR / LEXICON)
    print(f"[medtempo] {BANK}: {n} files verified against MANIFEST.json -> {DATA_DIR}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from-dir", type=Path, help="local release package holding <bank>/ and the lexicon")
    ap.add_argument("--dataset", help="accepted for the Web UI; there is one bank")
    ap.add_argument("--benchmark", default="medtempo")
    ap.add_argument("--banks-only", action="store_true", help="nothing to do at startup")
    ap.add_argument("--force", action="store_true", help="fetch again even if the bank is present")
    args = ap.parse_args()
    if args.banks_only:
        return
    if ready() and not args.force:
        print("[medtempo] bank already prepared")
        return
    fetch(args.from_dir)


if __name__ == "__main__":
    main()

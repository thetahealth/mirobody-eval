# Vendored: medtempo-bench (MedTEMPO-Bench harness and scoring)

Copied verbatim from medtempo-bench at tag `eval-protocol-v2` (commit `b407e45`), the protocol the
Health Memory Arena leaderboard for batch `202610` was scored with. Changes, and nothing else:

- imports rewritten from `medtempo.` to `evaluator.vendor.medtempo.`;
- `paths.py` rewritten to point at `configs/` here and `benchmark/data/medtempo/.data/`;
- `configs/run.toml` and `configs/source_tier.toml` copied from the same tag.
- `schema.py`: `_as_enum` uses a `TypeVar` instead of the PEP 695 `def _as_enum[E: Enum](...)`
  syntax, which needs Python 3.12; this repository runs on 3.11. Same behaviour.

Only the modules the leaderboard path needs are here: the run loop and evidence rendering
(`harness/`), the `browse` memory (`baselines/browse.py`), the submission schema, and the
scorer (`evaluation/metrics.py`). Everything is standard library.

Checked against the leaderboard's own records:

- replaying every recorded model call of the nine LLM rows through this loop rebuilt 1,799 of
  1,800 items byte for byte; the other one hit a retry prompt that quotes Python's JSON error
  text, which differs between Python versions;
- scoring every recorded submission with `evaluation/metrics.py` reproduced all 8,000 per-unit
  scores published in mirobody/MedTEMPO-Bench.

Do not edit these files to change behaviour: a change here is a change of the benchmark.

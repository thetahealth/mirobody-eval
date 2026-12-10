"""Paths of the vendored MedTEMPO code inside mirobody-eval.

The original module resolved everything from the medtempo-bench repository root. Here only two
places are needed: the run/source-tier configuration that ships with this package, and the bank
that `generator.medtempo.prepare_data` downloads.
"""

from __future__ import annotations

from pathlib import Path

CONFIG_DIR = Path(__file__).resolve().parent / "configs"
#: benchmark/data/medtempo/.data — units, presentations, gold and the ingredient lexicon
DATA_DIR = Path(__file__).resolve().parents[3] / "benchmark" / "data" / "medtempo" / ".data"

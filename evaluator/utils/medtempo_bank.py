"""Read one MedTEMPO-Bench item from the prepared bank (benchmark/data/medtempo/.data/).

Layout, as published in mirobody/MedTEMPO-Bench and fetched by `generator.medtempo.prepare_data`:

    .data/<bank>/units/<bank>/<item>.json          visible evidence (what the model may read)
    .data/<bank>/presentation/<bank>/<item>.json   age, sex, chief complaint
    .data/<bank>/gold/<bank>/<item>.json           truth: evidence validity, medication state
    .data/rxnorm_ingredients.json                  ingredient lexicon the medication score resolves names with

The target agent reads only units and presentation; gold is read by the evaluator alone.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from pathlib import Path

from evaluator.vendor.medtempo.corpus.presentation import StoredPresentation
from evaluator.vendor.medtempo.corpus.store import StoredGold, StoredUnit, read_json
from evaluator.vendor.medtempo.paths import DATA_DIR
from evaluator.vendor.medtempo.schema import Presentation


@dataclass(frozen=True)
class Item:
    unit: StoredUnit
    presentation: Presentation


def _file(bank: str, part: str, item: str) -> Path:
    return DATA_DIR / bank / part / bank / f"{item}.json"


def _missing(path: Path) -> FileNotFoundError:
    return FileNotFoundError(
        f"{path} is missing. Fetch the bank first:\n    uv run python -m generator.medtempo.prepare_data"
    )


def load_item(bank: str, item: str) -> Item:
    unit_path, pres_path = _file(bank, "units", item), _file(bank, "presentation", item)
    for p in (unit_path, pres_path):
        if not p.is_file():
            raise _missing(p)
    unit = StoredUnit.from_obj(read_json(unit_path))
    stored = StoredPresentation.from_obj(read_json(pres_path))
    return Item(unit=unit, presentation=stored.presentation)


def load_gold(bank: str, item: str) -> StoredGold | None:
    """The item's truth, or None when this bank's truth is not on disk."""
    path = _file(bank, "gold", item)
    return StoredGold.from_obj(read_json(path)) if path.is_file() else None


@cache
def ingredient_resolver():
    from evaluator.vendor.medtempo.corpus.med_items import IngredientLexicon

    path = DATA_DIR / "rxnorm_ingredients.json"
    if not path.is_file():
        raise _missing(path)
    return IngredientLexicon.from_json(path).resolve_rxcui

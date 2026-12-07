"""Load and cache the saved model bundles."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline


@lru_cache(maxsize=2)
def load_model_bundle(name: str) -> dict[str, object]:
    """Load a model bundle once and validate its serialized pipeline."""
    path = Path(__file__).resolve().parents[1] / "models" / name
    if not path.is_file():
        raise FileNotFoundError(f"Model artifact not found at {path}.")
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or not isinstance(bundle.get("pipeline"), Pipeline):
        raise ValueError(f"Invalid model bundle at {path}.")
    return bundle

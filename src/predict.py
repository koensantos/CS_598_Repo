"""Public prediction interface for NASA wear and AI4I failure models."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal, TypedDict

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.nasa.features import extract_signal_features
from src.nasa.load_data import SIGNAL_FIELDS

# Wear action boundaries in millimeters: Replace at/above 0.30; Watch from 0.20.
WEAR_REPLACE_THRESHOLD_MM = 0.30
WEAR_WATCH_THRESHOLD_MM = 0.20

# AI4I's probability cutoffs are tuned on training-fold out-of-fold validation
# predictions: Watch aims for >=90% recall; Maintain maximizes F1. The fitted
# values are stored with the model, so retraining cannot leave stale cutoffs here.
FAILURE_WATCH_TARGET_RECALL = 0.90

AI4I_READING_KEYS = (
    "type",
    "air_temp_k",
    "process_temp_k",
    "rot_speed_rpm",
    "torque_nm",
    "tool_wear_min",
)
AI4I_MODEL_COLUMNS = (
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
)


class WearPrediction(TypedDict):
    """Public result of a NASA wear estimate."""

    vb_estimate: float
    status: Literal["OK", "Watch", "Replace"]


class FailurePrediction(TypedDict):
    """Public result of an AI4I failure-risk estimate."""

    probability: float
    status: Literal["OK", "Watch", "Maintain"]


def _model_path(name: str) -> Path:
    """Resolve a saved model relative to the repository, not the caller's CWD."""
    return Path(__file__).resolve().parents[1] / "models" / name


@lru_cache(maxsize=2)
def _load_bundle(name: str) -> dict[str, object]:
    """Load a model bundle on first use and report missing artifacts explicitly."""
    path = _model_path(name)
    if not path.is_file():
        raise FileNotFoundError(
            f"Model artifact not found at {path}. Run the corresponding training script first."
        )
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or not isinstance(bundle.get("pipeline"), Pipeline):
        raise ValueError(f"Invalid model bundle at {path}.")
    return bundle


def _get_pipeline(bundle: dict[str, object]) -> Pipeline:
    """Return a validated sklearn pipeline from a deserialized model bundle."""
    pipeline = bundle.get("pipeline")
    if not isinstance(pipeline, Pipeline):
        raise ValueError("Model bundle does not contain a valid sklearn pipeline.")
    return pipeline


def extract_features_from_signals(signals: dict[str, object]) -> dict[str, float]:
    """Summarize six raw NASA sensor signals into the model's 42 signal features."""
    missing = set(SIGNAL_FIELDS) - set(signals)
    if missing:
        raise ValueError(f"Missing signal arrays: {sorted(missing)}")
    arrays = {name: np.asarray(signals[name], dtype=float) for name in SIGNAL_FIELDS}
    return extract_signal_features(arrays)


def predict_wear(features: dict[str, object]) -> WearPrediction:
    """Estimate NASA flank wear in millimeters and return its action status.

    ``features`` must contain DOC, feed, material, and the 42 values returned by
    ``extract_features_from_signals``.
    """
    bundle = _load_bundle("nasa_model.joblib")
    columns = bundle.get("feature_columns")
    if not isinstance(columns, list) or not all(isinstance(item, str) for item in columns):
        raise ValueError("NASA model bundle has an invalid feature schema.")
    missing = set(columns) - set(features)
    if missing:
        raise ValueError(f"Missing NASA model features: {sorted(missing)}")

    row: dict[str, object] = {}
    for column in columns:
        value = features[column]
        if column == "material":
            try:
                value = float(value)
            except (TypeError, ValueError) as error:
                raise ValueError("NASA material must be a numeric dataset code.") from error
            if not np.isfinite(value):
                raise ValueError("NASA material must be finite.")
        else:
            try:
                value = float(value)
            except (TypeError, ValueError) as error:
                raise ValueError(f"NASA feature {column!r} must be numeric.") from error
            if not np.isfinite(value):
                raise ValueError(f"NASA feature {column!r} must be finite.")
        row[column] = value

    pipeline = _get_pipeline(bundle)
    prediction = float(pipeline.predict(pd.DataFrame([row]))[0])
    if not np.isfinite(prediction):
        raise ValueError("NASA model produced a non-finite VB estimate.")
    if prediction >= WEAR_REPLACE_THRESHOLD_MM:
        status: Literal["OK", "Watch", "Replace"] = "Replace"
    elif prediction >= WEAR_WATCH_THRESHOLD_MM:
        status = "Watch"
    else:
        status = "OK"
    return {"vb_estimate": prediction, "status": status}


def predict_failure(readings: dict[str, object]) -> FailurePrediction:
    """Estimate AI4I failure probability and map it to OK, Watch, or Maintain."""
    missing = set(AI4I_READING_KEYS) - set(readings)
    if missing:
        raise ValueError(f"Missing AI4I readings: {sorted(missing)}")
    product_type = readings["type"]
    if product_type not in ("L", "M", "H"):
        raise ValueError("AI4I type must be one of 'L', 'M', or 'H'.")

    values = {
        "Air temperature [K]": readings["air_temp_k"],
        "Process temperature [K]": readings["process_temp_k"],
        "Rotational speed [rpm]": readings["rot_speed_rpm"],
        "Torque [Nm]": readings["torque_nm"],
        "Tool wear [min]": readings["tool_wear_min"],
    }
    row: dict[str, object] = {"Type": product_type}
    for name, value in values.items():
        try:
            numeric_value = float(value)
        except (TypeError, ValueError) as error:
            raise ValueError(f"AI4I reading {name!r} must be numeric.") from error
        if not np.isfinite(numeric_value):
            raise ValueError(f"AI4I reading {name!r} must be finite.")
        row[name] = numeric_value

    bundle = _load_bundle("ai4i_model.joblib")
    if tuple(bundle.get("feature_columns", ())) != AI4I_MODEL_COLUMNS:
        raise ValueError("AI4I model bundle has an unexpected feature schema.")
    try:
        watch_threshold = float(bundle["watch_threshold"])
        maintain_threshold = float(bundle["maintain_threshold"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            "AI4I model bundle has no validation-tuned status thresholds; retrain it."
        ) from error
    if not (
        0.0 <= watch_threshold <= maintain_threshold <= 1.0
    ):
        raise ValueError("AI4I model bundle contains invalid status thresholds.")

    pipeline = _get_pipeline(bundle)
    probability = float(
        pipeline.predict_proba(pd.DataFrame([row]))[0, 1]
    )
    if not np.isfinite(probability):
        raise ValueError("AI4I model produced a non-finite failure probability.")
    if probability >= maintain_threshold:
        status: Literal["OK", "Watch", "Maintain"] = "Maintain"
    elif probability >= watch_threshold:
        status = "Watch"
    else:
        status = "OK"
    return {"probability": probability, "status": status}

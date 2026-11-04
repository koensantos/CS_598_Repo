"""Extract per-run summary features from NASA milling sensor signals."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

from src.nasa.load_data import SIGNAL_FIELDS

VBStrategy = Literal["drop", "interpolate"]
STATISTICS = ("mean", "std", "rms", "peak_to_peak", "max", "kurtosis", "skew")


def extract_signal_features(signals: dict[str, np.ndarray]) -> dict[str, float]:
    """Compute seven summary statistics for each of the six raw signals."""
    missing_signals = set(SIGNAL_FIELDS) - set(signals)
    if missing_signals:
        raise ValueError(f"Missing signal arrays: {sorted(missing_signals)}")

    features: dict[str, float] = {}
    for name in SIGNAL_FIELDS:
        values = np.asarray(signals[name], dtype=float).reshape(-1)
        if values.size == 0:
            raise ValueError(f"Signal {name!r} must not be empty.")
        if not np.isfinite(values).all():
            raise ValueError(f"Signal {name!r} contains non-finite values.")
        standard_deviation = float(np.std(values))
        if standard_deviation == 0:
            raise ValueError(
                f"Signal {name!r} is constant; kurtosis and skew are undefined."
            )
        features.update(
            {
                f"{name}_mean": float(np.mean(values)),
                f"{name}_std": standard_deviation,
                f"{name}_rms": float(np.sqrt(np.mean(np.square(values)))),
                f"{name}_peak_to_peak": float(np.ptp(values)),
                f"{name}_max": float(np.max(values)),
                f"{name}_kurtosis": float(kurtosis(values, fisher=True, bias=False)),
                f"{name}_skew": float(skew(values, bias=False)),
            }
        )
    return features


def build_feature_table(
    metadata: pd.DataFrame,
    signals: dict[str, list[np.ndarray]],
) -> pd.DataFrame:
    """Return one row per run with metadata and 42 signal-summary features."""
    missing_metadata = {"case", "run", "DOC", "feed", "material", "VB"} - set(
        metadata.columns
    )
    if missing_metadata:
        raise ValueError(f"Missing metadata columns: {sorted(missing_metadata)}")
    missing_signals = set(SIGNAL_FIELDS) - set(signals)
    if missing_signals:
        raise ValueError(f"Missing signal lists: {sorted(missing_signals)}")
    if any(len(signals[name]) != len(metadata) for name in SIGNAL_FIELDS):
        raise ValueError("Each signal list must have one array per metadata row.")

    rows: list[dict[str, object]] = []
    for run_index, (_, row) in enumerate(metadata.reset_index(drop=True).iterrows()):
        record: dict[str, object] = {
            "case": row["case"],
            "run": row["run"],
            "run_index": run_index,
            "DOC": row["DOC"],
            "feed": row["feed"],
            "material": row["material"],
            "VB": row["VB"],
        }
        run_signals = {name: signals[name][run_index] for name in SIGNAL_FIELDS}
        record.update(extract_signal_features(run_signals))
        rows.append(record)
    return pd.DataFrame(rows)


def prepare_training_data(
    feature_table: pd.DataFrame,
    vb_strategy: VBStrategy = "drop",
) -> pd.DataFrame:
    """Prepare labeled runs, dropping missing VB by default.

    ``interpolate`` fills only interior gaps by linear interpolation within each
    case. Boundary gaps cannot be interpolated without extrapolation and are
    dropped afterward.
    """
    if vb_strategy not in ("drop", "interpolate"):
        raise ValueError("vb_strategy must be 'drop' or 'interpolate'.")
    if not {"case", "run", "VB"}.issubset(feature_table.columns):
        raise ValueError("Feature table must contain case, run, and VB columns.")

    prepared = feature_table.copy()
    if vb_strategy == "interpolate":
        prepared = prepared.sort_values(["case", "run"], kind="stable")
        prepared["VB"] = prepared.groupby("case", sort=False)["VB"].transform(
            lambda values: values.interpolate(method="linear", limit_area="inside")
        )

    # Default modeling behavior is to drop every run without a measured or
    # successfully interpolated target; no boundary extrapolation is performed.
    prepared = prepared.dropna(subset=["VB"]).reset_index(drop=True)
    return prepared

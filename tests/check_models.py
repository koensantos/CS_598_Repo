"""Smoke-test the saved models against deterministic, known examples."""

from __future__ import annotations

import math

from src.nasa.load_data import SIGNAL_FIELDS, load_nasa_data
from src.predict import extract_features_from_signals, predict_failure, predict_wear


def check_ai4i_examples() -> None:
    healthy = predict_failure(
        {
            "type": "M",
            "air_temp_k": 298.1,
            "process_temp_k": 308.6,
            "rot_speed_rpm": 1551,
            "torque_nm": 42.8,
            "tool_wear_min": 0,
        }
    )
    borderline = predict_failure(
        {
            "type": "L",
            "air_temp_k": 302.3,
            "process_temp_k": 311.0,
            "rot_speed_rpm": 1329,
            "torque_nm": 51.5,
            "tool_wear_min": 154,
        }
    )
    likely_failure = predict_failure(
        {
            "type": "M",
            "air_temp_k": 297.4,
            "process_temp_k": 308.8,
            "rot_speed_rpm": 1325,
            "torque_nm": 62.4,
            "tool_wear_min": 204,
        }
    )
    assert 0.0 <= healthy["probability"] < 1.0
    assert healthy["status"] == "OK"
    assert borderline["status"] == "Watch"
    assert likely_failure["probability"] >= 0.26666666666666666
    assert likely_failure["status"] == "Maintain"
    print("AI4I examples: healthy, borderline, and Maintain checks passed.")


def check_nasa_example() -> None:
    metadata, signals = load_nasa_data()
    matches = metadata.index[(metadata["case"] == 1) & (metadata["run"] == 1)]
    if len(matches) != 1:
        raise AssertionError("Expected bundled NASA case 1, run 1.")
    index = int(matches[0])
    row = metadata.iloc[index]
    signal_run = {name: signals[name][index] for name in SIGNAL_FIELDS}
    features = extract_features_from_signals(signal_run)
    features.update(
        {
            "DOC": float(row["DOC"]),
            "feed": float(row["feed"]),
            "material": float(row["material"]),
        }
    )
    result = predict_wear(features)
    assert math.isfinite(result["vb_estimate"])
    assert 0.0 <= result["vb_estimate"] <= 2.0
    assert result["status"] in ("OK", "Watch", "Replace")
    assert math.isclose(float(row["VB"]), 0.0, abs_tol=1e-12)
    print(
        "NASA case 1, run 1: "
        f"predicted {result['vb_estimate']:.3f} mm, measured {float(row['VB']):.3f} mm."
    )


if __name__ == "__main__":
    check_ai4i_examples()
    check_nasa_example()

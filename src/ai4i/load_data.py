"""Load and validate the AI4I 2020 predictive-maintenance CSV."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

EXPECTED_COLUMNS = (
    "UDI",
    "Product ID",
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Machine failure",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
)


def _default_csv_path() -> Path:
    """Find the AI4I CSV in the repository root or the conventional data folder."""
    root = Path(__file__).resolve().parents[2]
    candidates = (root / "data" / "ai4i2020.csv", root / "ai4i2020.csv")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    expected = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"Could not find the AI4I dataset. Checked: {expected}")


def load_ai4i_data(csv_path: str | Path | None = None) -> pd.DataFrame:
    """Load AI4I rows, checking the expected schema and values without imputing."""
    path = Path(csv_path) if csv_path is not None else _default_csv_path()
    data = pd.read_csv(path)
    missing_columns = set(EXPECTED_COLUMNS) - set(data.columns)
    if missing_columns:
        raise ValueError(f"{path} is missing expected columns: {sorted(missing_columns)}")
    if data.isna().any().any():
        missing = data.columns[data.isna().any()].tolist()
        raise ValueError(f"{path} contains missing values in columns: {missing}")
    if not data["Type"].isin(("L", "M", "H")).all():
        raise ValueError(f'{path} contains unexpected values in the "Type" column.')
    if not data["Machine failure"].isin((0, 1)).all():
        raise ValueError(f'{path} contains values other than 0 and 1 for "Machine failure".')
    return data.loc[:, EXPECTED_COLUMNS].copy()


if __name__ == "__main__":
    ai4i_data = load_ai4i_data()
    failures = int(ai4i_data["Machine failure"].sum())
    print(f"Loaded {len(ai4i_data)} AI4I rows.")
    print(f"Machine failures: {failures}")

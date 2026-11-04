"""Load NASA milling metadata and keep each run's raw signals separately."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.io import loadmat

METADATA_FIELDS = ("case", "run", "time", "DOC", "feed", "material", "VB")
SIGNAL_FIELDS = (
    "smcAC",
    "smcDC",
    "vib_table",
    "vib_spindle",
    "AE_table",
    "AE_spindle",
)


def _default_mat_path() -> Path:
    """Find the repository's expected MAT file or its supplied ZIP archive."""
    root = Path(__file__).resolve().parents[2]
    candidates = (
        root / "data" / "mill.mat",
        root / "3. Milling" / "mill.zip",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    expected = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"Could not find the NASA dataset. Checked: {expected}")


def _load_mat_file(path: Path) -> dict[str, object]:
    """Read a MAT file directly, including one stored inside mill.zip."""
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as archive:
            mat_names = [name for name in archive.namelist() if name.endswith("mill.mat")]
            if len(mat_names) != 1:
                raise ValueError(
                    f"Expected exactly one mill.mat in {path}, found {len(mat_names)}."
                )
            return loadmat(BytesIO(archive.read(mat_names[0])))
    return loadmat(path)


def _scalar(value: np.ndarray) -> object:
    """Convert a MATLAB scalar array to its Python scalar value."""
    result = np.asarray(value).squeeze()
    if result.ndim != 0:
        raise ValueError(f"Expected a scalar MATLAB field, got shape {result.shape}.")
    return result.item()


def load_nasa_data(
    mat_path: str | Path | None = None,
) -> tuple[pd.DataFrame, dict[str, list[np.ndarray]]]:
    """Load per-run metadata and aligned lists of raw signal arrays.

    The signal list at index ``i`` belongs to metadata row ``i``. If no path is
    provided, the loader checks ``data/mill.mat`` and then ``3. Milling/mill.zip``.
    """
    path = Path(mat_path) if mat_path is not None else _default_mat_path()
    contents = _load_mat_file(path)
    if "mill" not in contents:
        raise ValueError(f'{path} does not contain the expected "mill" variable.')

    runs = np.asarray(contents["mill"]).reshape(-1)
    field_names = runs.dtype.names
    if field_names is None:
        raise ValueError('The "mill" variable is not a MATLAB struct array.')
    required_fields = set(METADATA_FIELDS) | set(SIGNAL_FIELDS)
    missing_fields = required_fields - set(field_names)
    if missing_fields:
        raise ValueError(f'The "mill" struct is missing fields: {sorted(missing_fields)}')

    metadata_rows: list[dict[str, object]] = []
    signals = {name: [] for name in SIGNAL_FIELDS}
    for run in runs:
        metadata_rows.append(
            {name: _scalar(run[name]) for name in METADATA_FIELDS}
        )
        for name in SIGNAL_FIELDS:
            signal = np.asarray(run[name], dtype=float).reshape(-1).copy()
            signals[name].append(signal)

    metadata = pd.DataFrame(metadata_rows, columns=METADATA_FIELDS)
    metadata["VB"] = pd.to_numeric(metadata["VB"], errors="raise")
    return metadata, signals


if __name__ == "__main__":
    run_metadata, _ = load_nasa_data()
    missing_vb = int(run_metadata["VB"].isna().sum())
    print(f"Loaded {len(run_metadata)} NASA runs.")
    print(f"Runs with missing VB: {missing_vb}")

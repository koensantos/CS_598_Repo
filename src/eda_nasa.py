"""Create exploratory plots for NASA milling tool-wear data."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.nasa.load_data import SIGNAL_FIELDS, load_nasa_data


def create_nasa_figures(output_dir: str | Path = "reports/figures") -> None:
    """Save per-case wear plots and an example run's six signal plots."""
    metadata, signals = load_nasa_data()
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    cases = sorted(metadata["case"].unique())
    fig, axes = plt.subplots(4, 4, figsize=(16, 12), sharex=False, sharey=True)
    for case, axis in zip(cases, axes.flat):
        case_rows = metadata.loc[metadata["case"] == case]
        observed = case_rows.dropna(subset=["VB"])
        axis.plot(observed["run"], observed["VB"], marker="o", linewidth=1)
        axis.set_title(f"Case {case} ({len(observed)}/{len(case_rows)} measured)")
        axis.set_xlabel("Run")
        axis.set_ylabel("VB (mm)")
        axis.grid(True, alpha=0.25)
    fig.suptitle("NASA milling flank wear by case")
    fig.tight_layout()
    fig.savefig(output_path / "nasa_vb_by_case.png", dpi=150)
    plt.close(fig)

    example_index = 0
    example = metadata.iloc[example_index]
    fig, axes = plt.subplots(3, 2, figsize=(14, 10))
    for name, axis in zip(SIGNAL_FIELDS, axes.flat):
        signal = signals[name][example_index]
        axis.plot(np.arange(signal.size), signal, linewidth=0.6)
        axis.set_title(name)
        axis.set_xlabel("Sample")
        axis.set_ylabel("Amplitude")
        axis.grid(True, alpha=0.2)
    fig.suptitle(
        f"NASA example signals: case {example['case']}, run {example['run']}"
    )
    fig.tight_layout()
    fig.savefig(output_path / "nasa_example_signals.png", dpi=150)
    plt.close(fig)
    print(f"Saved NASA EDA figures to {output_path.resolve()}")


if __name__ == "__main__":
    create_nasa_figures()

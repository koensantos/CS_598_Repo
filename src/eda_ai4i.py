"""Create exploratory plots for the AI4I 2020 predictive-maintenance data."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.ai4i.load_data import load_ai4i_data

NUMERIC_FEATURES = (
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
)


def create_ai4i_figures(output_dir: str | Path = "reports/figures") -> None:
    """Save class-balance, feature-distribution, and correlation figures."""
    data = load_ai4i_data()
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    labels = data["Machine failure"]

    counts = labels.value_counts().reindex((0, 1), fill_value=0)
    fig, axis = plt.subplots(figsize=(6, 4))
    axis.bar(("No failure", "Failure"), counts.to_numpy(), color=("#4C78A8", "#E45756"))
    axis.set_ylabel("Rows")
    axis.set_title("AI4I machine-failure class balance")
    for position, count in enumerate(counts):
        axis.text(position, count, str(count), ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(output_path / "ai4i_class_balance.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(3, 2, figsize=(13, 13))
    for feature, axis in zip(NUMERIC_FEATURES, axes.flat):
        for failure, label, color in (
            (0, "No failure", "#4C78A8"),
            (1, "Failure", "#E45756"),
        ):
            values = data.loc[labels == failure, feature]
            axis.hist(
                values,
                bins=30,
                density=True,
                alpha=0.5,
                color=color,
                label=label,
            )
        axis.set_title(feature)
        axis.set_ylabel("Density")
        axis.legend()
        axis.grid(True, alpha=0.2)

    type_axis = axes.flat[-1]
    type_proportions = pd.crosstab(
        data["Type"], labels, normalize="columns"
    ).reindex(index=("L", "M", "H"), columns=(0, 1), fill_value=0)
    type_proportions.plot(
        kind="bar",
        ax=type_axis,
        color=("#4C78A8", "#E45756"),
    )
    type_axis.set_title("Product type by machine-failure label")
    type_axis.set_xlabel("Type")
    type_axis.set_ylabel("Within-class proportion")
    type_axis.legend(("No failure", "Failure"))
    type_axis.grid(True, axis="y", alpha=0.2)
    fig.suptitle("AI4I input-feature distributions by failure label")
    fig.tight_layout()
    fig.savefig(output_path / "ai4i_feature_distributions.png", dpi=150)
    plt.close(fig)

    # Failure-mode columns are excluded here as well as from model inputs to avoid
    # presenting target causes as predictive features.
    correlation_data = data.loc[
        :, (*NUMERIC_FEATURES, "Machine failure")
    ]
    correlation = correlation_data.corr(numeric_only=True)
    fig, axis = plt.subplots(figsize=(9, 7))
    image = axis.imshow(correlation.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1)
    axis.set_xticks(np.arange(len(correlation.columns)), labels=correlation.columns, rotation=45, ha="right")
    axis.set_yticks(np.arange(len(correlation.index)), labels=correlation.index)
    axis.set_title("AI4I numeric-feature correlation")
    fig.colorbar(image, ax=axis, label="Pearson correlation")
    fig.tight_layout()
    fig.savefig(output_path / "ai4i_correlation.png", dpi=150)
    plt.close(fig)
    print(f"Saved AI4I EDA figures to {output_path.resolve()}")


if __name__ == "__main__":
    create_ai4i_figures()

"""Train and evaluate NASA milling wear regressors with case-held-out folds."""

from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.nasa.features import build_feature_table, prepare_training_data
from src.nasa.load_data import load_nasa_data

RANDOM_STATE = 42
N_SPLITS = 5
EXCLUDED_COLUMNS = {"case", "run", "run_index", "VB"}
MODEL_NAMES = ("Ridge", "RandomForest")


def _build_pipeline(model_name: str, feature_columns: list[str]) -> Pipeline:
    """Create a regression pipeline with imputation and material encoding."""
    numeric_columns = [column for column in feature_columns if column != "material"]
    preprocess = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        # Compress extreme finite sensor summaries without dropping runs.
                        ("compress", FunctionTransformer(np.arcsinh, feature_names_out="one-to-one")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_columns,
            ),
            (
                "material",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                ["material"],
            ),
        ]
    )
    if model_name == "Ridge":
        estimator = Ridge()
    elif model_name == "RandomForest":
        estimator = RandomForestRegressor(
            n_estimators=300,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    else:
        raise ValueError(f"Unknown NASA model: {model_name}")
    return Pipeline(steps=[("preprocess", preprocess), ("model", estimator)])


def _regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Calculate regression metrics for a fold or pooled out-of-fold data."""
    return {
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "mae": float(mean_absolute_error(actual, predicted)),
        "r2": float(r2_score(actual, predicted)),
    }


def train_nasa(
    results_path: str | Path = "reports/results_nasa.csv",
    model_path: str | Path = "models/nasa_model.joblib",
    figure_path: str | Path = "reports/figures/nasa_predicted_vs_actual.png",
) -> pd.DataFrame:
    """Evaluate regressors by held-out case and save metrics, plot, and best model."""
    metadata, signals = load_nasa_data()
    feature_table = build_feature_table(metadata, signals)
    # Drop unlabeled runs by default; interpolation remains an explicit alternative.
    data = prepare_training_data(feature_table, vb_strategy="drop")
    feature_columns = [
        column for column in data.columns if column not in EXCLUDED_COLUMNS
    ]
    X = data.loc[:, feature_columns]
    y = data["VB"].to_numpy(dtype=float)
    groups = data["case"].to_numpy()
    splitter = GroupKFold(n_splits=N_SPLITS)

    result_rows: list[dict[str, object]] = []
    out_of_fold: dict[str, np.ndarray] = {
        name: np.full(len(data), np.nan) for name in MODEL_NAMES
    }
    for model_name in MODEL_NAMES:
        fold_metrics: list[dict[str, float]] = []
        for fold, (train_indices, test_indices) in enumerate(
            splitter.split(X, y, groups), start=1
        ):
            pipeline = _build_pipeline(model_name, feature_columns)
            pipeline.fit(X.iloc[train_indices], y[train_indices])
            predictions = pipeline.predict(X.iloc[test_indices])
            out_of_fold[model_name][test_indices] = predictions
            metrics = _regression_metrics(y[test_indices], predictions)
            fold_metrics.append(metrics)
            result_rows.append(
                {"model": model_name, "split": f"fold_{fold}", **metrics}
            )

        pooled_metrics = _regression_metrics(y, out_of_fold[model_name])
        result_rows.append(
            {"model": model_name, "split": "oof_all_cases", **pooled_metrics}
        )
        result_rows.append(
            {
                "model": model_name,
                "split": "fold_mean",
                **{
                    metric: float(np.mean([fold[metric] for fold in fold_metrics]))
                    for metric in ("rmse", "mae", "r2")
                },
            }
        )
        result_rows.append(
            {
                "model": model_name,
                "split": "fold_std",
                **{
                    metric: float(np.std([fold[metric] for fold in fold_metrics], ddof=1))
                    for metric in ("rmse", "mae", "r2")
                },
            }
        )

    overall_rmse = {
        name: _regression_metrics(y, out_of_fold[name])["rmse"]
        for name in MODEL_NAMES
    }
    best_model_name = min(overall_rmse, key=overall_rmse.get)
    best_predictions = out_of_fold[best_model_name]

    result_frame = pd.DataFrame(result_rows)
    result_file = Path(results_path)
    result_file.parent.mkdir(parents=True, exist_ok=True)
    result_frame.to_csv(result_file, index=False)

    plot_file = Path(figure_path)
    plot_file.parent.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(7, 6))
    axis.scatter(y, best_predictions, alpha=0.75)
    bounds = (min(float(np.min(y)), float(np.min(best_predictions))),
              max(float(np.max(y)), float(np.max(best_predictions))))
    axis.plot(bounds, bounds, linestyle="--", color="black", linewidth=1)
    axis.set_xlabel("Measured VB (mm)")
    axis.set_ylabel("Out-of-fold predicted VB (mm)")
    axis.set_title(f"NASA held-out-case predictions: {best_model_name}")
    axis.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(plot_file, dpi=150)
    plt.close(fig)

    final_model = _build_pipeline(best_model_name, feature_columns)
    final_model.fit(X, y)
    model_file = Path(model_path)
    model_file.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": final_model,
            "model_name": best_model_name,
            "feature_columns": feature_columns,
        },
        model_file,
    )

    print(f"NASA labeled runs: {len(data)} across {data['case'].nunique()} cases.")
    print(f"Best model by pooled case-held-out RMSE: {best_model_name}")
    print(result_frame.to_string(index=False))
    print(f"Saved results: {result_file.resolve()}")
    print(f"Saved plot: {plot_file.resolve()}")
    print(f"Saved model: {model_file.resolve()}")
    return result_frame


if __name__ == "__main__":
    train_nasa()

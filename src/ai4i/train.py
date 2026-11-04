"""Train and evaluate AI4I machine-failure classifiers without target leakage."""

from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.ai4i.load_data import load_ai4i_data

RANDOM_STATE = 42
TEST_SIZE = 0.2
N_SPLITS = 5
WATCH_TARGET_RECALL = 0.90
TARGET = "Machine failure"
CATEGORICAL_FEATURES = ["Type"]
NUMERIC_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
# Exclude IDs and the five failure-mode causes: they directly encode the target.
MODEL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
MODEL_NAMES = ("LogisticRegression", "RandomForest")


def _build_pipeline(model_name: str) -> Pipeline:
    """Create a classifier pipeline with one-hot encoding and class weighting."""
    preprocess = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                NUMERIC_FEATURES,
            ),
            (
                "type",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    if model_name == "LogisticRegression":
        estimator = LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=RANDOM_STATE,
        )
    elif model_name == "RandomForest":
        estimator = RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    else:
        raise ValueError(f"Unknown AI4I model: {model_name}")
    return Pipeline(steps=[("preprocess", preprocess), ("model", estimator)])


def _metrics(
    actual: np.ndarray, probabilities: np.ndarray, threshold: float
) -> dict[str, float | int]:
    """Calculate thresholded classification metrics and confusion counts."""
    predicted = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=(0, 1)).ravel()
    return {
        "precision": float(precision_score(actual, predicted, zero_division=0)),
        "recall": float(recall_score(actual, predicted, zero_division=0)),
        "f1": float(f1_score(actual, predicted, zero_division=0)),
        "pr_auc": float(average_precision_score(actual, probabilities)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def _select_f1_threshold(actual: np.ndarray, probabilities: np.ndarray) -> float:
    """Choose the F1-maximizing threshold using validation predictions only."""
    precision, recall, thresholds = precision_recall_curve(actual, probabilities)
    if thresholds.size == 0:
        raise ValueError("Cannot tune a threshold without validation probabilities.")
    f1_values = (
        2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    )
    best_f1 = np.max(f1_values)
    # On a tie, prefer the larger threshold as the more conservative choice.
    best_indices = np.flatnonzero(np.isclose(f1_values, best_f1))
    return float(thresholds[best_indices[-1]])


def _select_recall_threshold(
    actual: np.ndarray,
    probabilities: np.ndarray,
    target_recall: float = WATCH_TARGET_RECALL,
) -> float:
    """Choose the highest validation threshold that reaches the requested recall."""
    precision, recall, thresholds = precision_recall_curve(actual, probabilities)
    if thresholds.size == 0:
        raise ValueError("Cannot tune a threshold without validation probabilities.")
    eligible = np.flatnonzero(recall[:-1] >= target_recall)
    if eligible.size == 0:
        raise ValueError(f"No threshold reaches the requested recall of {target_recall}.")
    return float(thresholds[eligible[-1]])


def _plot_results(
    y_test: np.ndarray,
    test_probabilities: dict[str, np.ndarray],
    thresholds: dict[str, float],
    best_model_name: str,
    figure_dir: Path,
) -> None:
    """Save held-out-test precision-recall curves and best-model confusion matrix."""
    figure_dir.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(7, 6))
    for name, probabilities in test_probabilities.items():
        precision, recall, _ = precision_recall_curve(y_test, probabilities)
        area = average_precision_score(y_test, probabilities)
        axis.plot(recall, precision, label=f"{name} (AP={area:.3f})")
    prevalence = float(np.mean(y_test))
    axis.axhline(prevalence, linestyle="--", color="gray", label="Positive prevalence")
    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")
    axis.set_title("AI4I held-out test precision-recall")
    axis.legend()
    axis.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(figure_dir / "ai4i_precision_recall.png", dpi=150)
    plt.close(fig)

    predicted = (test_probabilities[best_model_name] >= thresholds[best_model_name]).astype(
        int
    )
    matrix = confusion_matrix(y_test, predicted, labels=(0, 1))
    fig, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks((0, 1), labels=("No failure", "Failure"))
    axis.set_yticks((0, 1), labels=("No failure", "Failure"))
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Actual")
    axis.set_title(f"AI4I held-out confusion matrix: {best_model_name}")
    for (row, column), value in np.ndenumerate(matrix):
        axis.text(column, row, str(value), ha="center", va="center")
    fig.colorbar(image, ax=axis, label="Rows")
    fig.tight_layout()
    fig.savefig(figure_dir / "ai4i_confusion_matrix.png", dpi=150)
    plt.close(fig)


def train_ai4i(
    results_path: str | Path = "reports/results_ai4i.csv",
    model_path: str | Path = "models/ai4i_model.joblib",
    figure_dir: str | Path = "reports/figures",
) -> pd.DataFrame:
    """Cross-validate, threshold-tune on training folds, and evaluate a held-out test."""
    data = load_ai4i_data()
    X = data.loc[:, MODEL_FEATURES]
    y = data[TARGET].to_numpy(dtype=int)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    splitter = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    result_rows: list[dict[str, object]] = []
    tuned_thresholds: dict[str, float] = {}
    watch_thresholds: dict[str, float] = {}
    test_probabilities: dict[str, np.ndarray] = {}
    cv_pr_auc_means: dict[str, float] = {}

    for model_name in MODEL_NAMES:
        oof_probabilities = np.full(len(X_train), np.nan)
        fold_actuals: list[np.ndarray] = []
        fold_probabilities: list[np.ndarray] = []
        for fold, (train_indices, validation_indices) in enumerate(
            splitter.split(X_train, y_train), start=1
        ):
            pipeline = _build_pipeline(model_name)
            pipeline.fit(X_train.iloc[train_indices], y_train[train_indices])
            probabilities = pipeline.predict_proba(
                X_train.iloc[validation_indices]
            )[:, 1]
            oof_probabilities[validation_indices] = probabilities
            fold_actuals.append(y_train[validation_indices])
            fold_probabilities.append(probabilities)

        threshold = _select_f1_threshold(y_train, oof_probabilities)
        watch_threshold = min(
            _select_recall_threshold(y_train, oof_probabilities),
            threshold,
        )
        tuned_thresholds[model_name] = threshold
        watch_thresholds[model_name] = watch_threshold
        fold_pr_aucs: list[float] = []
        for fold, (actual, probabilities) in enumerate(
            zip(fold_actuals, fold_probabilities), start=1
        ):
            metrics = _metrics(actual, probabilities, threshold)
            fold_pr_aucs.append(float(metrics["pr_auc"]))
            result_rows.append(
                {
                    "model": model_name,
                    "split": f"cv_fold_{fold}",
                    "watch_threshold": watch_threshold,
                    "maintain_threshold": threshold,
                    **metrics,
                }
            )

        cv_metrics = _metrics(y_train, oof_probabilities, threshold)
        result_rows.append(
            {
                "model": model_name,
                "split": "cv_oof_train",
                "watch_threshold": watch_threshold,
                "maintain_threshold": threshold,
                **cv_metrics,
            }
        )
        fold_metric_values = {
            metric: [
                float(_metrics(actual, probabilities, threshold)[metric])
                for actual, probabilities in zip(fold_actuals, fold_probabilities)
            ]
            for metric in ("precision", "recall", "f1", "pr_auc")
        }
        result_rows.append(
            {
                "model": model_name,
                "split": "cv_fold_mean",
                "watch_threshold": watch_threshold,
                "maintain_threshold": threshold,
                **{
                    metric: float(np.mean(values))
                    for metric, values in fold_metric_values.items()
                },
            }
        )
        result_rows.append(
            {
                "model": model_name,
                "split": "cv_fold_std",
                "watch_threshold": watch_threshold,
                "maintain_threshold": threshold,
                **{
                    metric: float(np.std(values, ddof=1))
                    for metric, values in fold_metric_values.items()
                },
            }
        )
        cv_pr_auc_means[model_name] = float(np.mean(fold_pr_aucs))

        training_pipeline = _build_pipeline(model_name)
        training_pipeline.fit(X_train, y_train)
        probabilities = training_pipeline.predict_proba(X_test)[:, 1]
        test_probabilities[model_name] = probabilities
        result_rows.append(
            {
                "model": model_name,
                "split": "held_out_test",
                "watch_threshold": watch_threshold,
                "maintain_threshold": threshold,
                **_metrics(y_test, probabilities, threshold),
            }
        )

    # Choose the deployed model by training-only cross-validated PR-AUC, not test scores.
    best_model_name = max(cv_pr_auc_means, key=cv_pr_auc_means.get)
    result_frame = pd.DataFrame(result_rows)
    result_file = Path(results_path)
    result_file.parent.mkdir(parents=True, exist_ok=True)
    result_frame.to_csv(result_file, index=False)

    _plot_results(
        y_test,
        test_probabilities,
        tuned_thresholds,
        best_model_name,
        Path(figure_dir),
    )

    # Refit the selected pipeline on all available labeled rows for deployment.
    final_model = _build_pipeline(best_model_name)
    final_model.fit(X, y)
    model_file = Path(model_path)
    model_file.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": final_model,
            "model_name": best_model_name,
            "feature_columns": MODEL_FEATURES,
            "threshold": tuned_thresholds[best_model_name],
            "watch_threshold": watch_thresholds[best_model_name],
            "maintain_threshold": tuned_thresholds[best_model_name],
        },
        model_file,
    )

    print(f"AI4I rows: {len(data)}; held-out test rows: {len(y_test)}.")
    print(f"Best model by training CV mean PR-AUC: {best_model_name}")
    print(
        "Watch threshold targets 90% recall; Maintain threshold maximizes F1 "
        "on training-fold OOF predictions."
    )
    print(result_frame.to_string(index=False))
    print(f"Saved results: {result_file.resolve()}")
    print(f"Saved figures: {Path(figure_dir).resolve()}")
    print(f"Saved model: {model_file.resolve()}")
    return result_frame


if __name__ == "__main__":
    train_ai4i()

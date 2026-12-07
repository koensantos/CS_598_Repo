# Predictive Maintenance for Milling Machines

This project contains two separate predictive models:

- **NASA milling tool wear:** estimates flank wear `VB` in millimeters from per-run sensor summaries and machining metadata.
- **AI4I 2020 machine failure:** estimates the probability of machine failure from operating readings.

The datasets answer different questions and are loaded, trained, and evaluated independently.

## Requirements and setup

Use Python 3.10 or newer. From the repository root, create and activate a virtual environment, then install the dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Required data files in this checkout are:

- NASA: `3. Milling\mill.zip`, containing `mill.mat`. The loader also supports `data\mill.mat`.
- AI4I: `ai4i2020.csv` in the repository root. The loader also supports `data\ai4i2020.csv`.

The loaders report an error if a required dataset is missing or has an unexpected schema.

## Running the project

Run commands from the repository root.

### Streamlit demo app

Install the requirements and start the interactive app:

```powershell
pip install -r requirements.txt
streamlit run app.py
```

The app has an AI4I machine-failure tab and a NASA tool-wear tab. The NASA tab uses the existing loader's default dataset lookup (`data\mill.mat`, then `3. Milling\mill.zip` in this checkout) and the trained model in `models\nasa_model.joblib`.

### Load data

```powershell
python -m src.nasa.load_data
python -m src.ai4i.load_data
```

The NASA loader returns a one-row-per-run metadata DataFrame and separate, row-aligned raw signal lists. It reports the number of runs with missing `VB`. The AI4I loader validates and returns the dataset without imputation.

### Exploratory plots

```powershell
python -m src.eda_nasa
python -m src.eda_ai4i
```

Figures are written to `reports\figures\`. NASA plots measured `VB` by run and example sensor signals. AI4I plots class balance, feature distributions, and a numeric-input correlation heatmap.

### NASA feature extraction and training

`src.nasa.features.build_feature_table(metadata, signals)` produces one row per run, including case/run identifiers, `DOC`, `feed`, `material`, `VB`, and seven summary statistics for each of the six sensor signals.

```powershell
python -m src.nasa.train
```

The default training data drops runs whose `VB` is missing. To compare interpolated targets in code, pass the feature table to `prepare_training_data(feature_table, vb_strategy="interpolate")`. Interpolation is linear within each case; values at case boundaries are not extrapolated and those rows are dropped.

NASA training compares Ridge and Random Forest using five-fold `GroupKFold` with `case` as the group. No case is shared between a fold's training and test partitions. Per-fold and pooled out-of-fold metrics are saved in `reports\results_nasa.csv`; the pooled out-of-fold predictions are plotted in `reports\figures\nasa_predicted_vs_actual.png`. The selected model is saved to `models\nasa_model.joblib`.

### AI4I training

```powershell
python -m src.ai4i.train
```

AI4I training compares class-weighted Logistic Regression and Random Forest. It uses a stratified 80/20 holdout and stratified five-fold CV on the training partition. `UDI`, `Product ID`, and the failure-mode columns `TWF`, `HDF`, `PWF`, `OSF`, and `RNF` are excluded from model inputs to prevent target leakage; `Type` is one-hot encoded.

The `Watch` boundary is tuned to target 90% recall, and the `Maintain` boundary maximizes F1. Both are selected from training-only out-of-fold predictions, not the held-out test set. The result table, including precision, recall, F1, PR-AUC and confusion counts, is saved to `reports\results_ai4i.csv`. Precision-recall and confusion-matrix plots are saved under `reports\figures\`. The selected model and thresholds are saved to `models\ai4i_model.joblib`.

## Prediction API

The public functions are in `src.predict`. Train the corresponding model first so its artifact exists in `models\`.

### NASA wear

`predict_wear(features)` expects `DOC`, `feed`, `material`, and the 42 signal-summary keys returned by `extract_features_from_signals(signals)`.

```python
import numpy as np

from src.predict import extract_features_from_signals, predict_wear

# Replace these example arrays with one run's six sensor signals.
samples = np.linspace(0, 2 * np.pi, 9000, endpoint=False)
signals = {
    name: np.sin(samples)
    for name in (
        "smcAC",
        "smcDC",
        "vib_table",
        "vib_spindle",
        "AE_table",
        "AE_spindle",
    )
}
features = extract_features_from_signals(signals)
features.update({"DOC": 1.5, "feed": 0.5, "material": 1})
result = predict_wear(features)
print(result)
# {"vb_estimate": <float>, "status": "OK" | "Watch" | "Replace"}
```

Wear status uses `VB >= 0.30 mm` for `Replace`, `0.20 <= VB < 0.30 mm` for `Watch`, and below `0.20 mm` for `OK`.

### AI4I failure

`predict_failure(readings)` expects these keys: `type` (`"L"`, `"M"`, or `"H"`), `air_temp_k`, `process_temp_k`, `rot_speed_rpm`, `torque_nm`, and `tool_wear_min`.

```python
from src.predict import predict_failure

readings = {
    "type": "L",
    "air_temp_k": 298.1,
    "process_temp_k": 308.6,
    "rot_speed_rpm": 1551,
    "torque_nm": 42.8,
    "tool_wear_min": 0,
}
result = predict_failure(readings)
print(result)
# {"probability": <float>, "status": "OK" | "Watch" | "Maintain"}
```

The function returns the model's failure probability and applies the validation-tuned status thresholds stored in the model artifact.

## Current results

Results below were produced from the data files in this checkout. See the CSV result tables for per-fold values.

### NASA milling

The dataset has 167 runs across 16 cases; 21 runs have missing `VB`. With those runs dropped, the selected Random Forest achieved pooled case-held-out out-of-fold **RMSE 0.194 mm, MAE 0.131 mm, and R² 0.444**. Across folds, mean RMSE was **0.184 mm** with standard deviation **0.070 mm**.

The data also contains a serious sensor-value outlier: case 2, run 1 has finite readings as large as approximately `10^34`. It is retained rather than silently removed, but it destabilizes Ridge regression, which had very poor results in one held-out-case fold. The small number of cases and this outlier make the estimates noisy; do not treat them as broad performance guarantees.

### AI4I 2020

On the stratified held-out test partition, the selected Random Forest achieved **precision 0.727, recall 0.706, F1 0.716, and PR-AUC 0.777**. At the tuned `Maintain` threshold, its confusion counts were **TN 1914, FP 18, FN 20, TP 48**. Its thresholds were tuned from training-only out-of-fold predictions: `Watch` at approximately `0.0567`, `Maintain` at approximately `0.2667`.

## Limitations

- **AI4I is synthetic and has no time dimension.** Tool wear is an input feature, not a quantity forecast over time. Its failure probability is not a forecast of when a failure will occur.
- **The NASA milling dataset is small** (167 runs across 16 cases), and its case-held-out validation results vary substantially. Its sensor outlier further limits conclusions.
- A model status is an aid for a class project, not a substitute for inspection, maintenance procedures, or safety controls.

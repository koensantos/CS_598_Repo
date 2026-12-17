# Predictive Maintenance for Milling Machines

**Stevens CS 598 project** demonstrating two independent predictive-maintenance models:

- **NASA milling tool wear:** estimates flank wear `VB` in millimeters from machining metadata and six sensor signals.
- **AI4I 2020 machine failure:** estimates failure probability from six operating readings.

The models use separate datasets and are not linked. This is a class-project demo, not a safety system or maintenance authority.

## Run locally

The repository includes both saved model artifacts and the datasets required by the app. Python 3.11 or newer is recommended. From the repository root in PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Streamlit prints a local URL (normally `http://localhost:8501`). After dependencies are installed, the final command starts the app without network access or model training. Stop it with `Ctrl+C`.

The pinned `scikit-learn==1.7.2` matches the version used to serialize the supplied model artifacts. Keep it pinned unless both models are deliberately retrained and re-saved.

## App walkthrough

### Overall machine status

The summary combines the current model results and retains prior action-required
findings for the current app session. AI4I **Maintain** and NASA **Replace**
predictions are added to its history, including their time, source, and result.
The overall badge stays at the most severe current or retained status. **Watch**
results are not retained, and this in-memory history clears when the app session
ends.

### Machine failure · AI4I

1. Select an example preset: **Healthy**, **Borderline**, or **Likely failure**.
2. The six editable inputs are product type, air temperature (K), process temperature (K), rotational speed (rpm), torque (Nm), and tool wear (min).
3. Select **Predict failure**. The app shows the probability and an **OK** or **Maintain** badge. The Maintain cutoff is `0.266666…`, the tuned cutoff saved with the model; the lower Watch cutoff is also disclosed in the panel.
4. A Maintain alert recommends scheduling a maintenance inspection.

### Tool wear · NASA

1. Choose a NASA case and run. Case 1, run 1 is preselected and has a measured VB value.
2. The depth of cut, feed, and material code default to that run's metadata and remain editable.
3. Select **Run NASA example** to predict from the bundled raw signals, or upload a CSV and choose **Estimate uploaded CSV**.
4. The upload must contain one raw sample per row and columns named `smcAC`, `smcDC`, `vib_table`, `vib_spindle`, `AE_table`, and `AE_spindle`. The app uses the same seven statistics per signal as model training.
5. View the estimated value, measured VB when available, status summary, a raw signal chart, and measured-versus-predicted wear progression for the selected case.
6. Wear boundaries are configurable constants in `src/status.py`: Watch at 0.20 mm and Replace at 0.30 mm. These existing project thresholds are illustrative.

The overall status card uses the worst currently available result. The AI4I and NASA results remain independent; one model does not feed the other.

## Models, data, and existing artifacts

| Model | Saved artifact | Expected inputs | Reported held-out performance |
|---|---|---|---|
| NASA Random Forest regressor | `models/nasa_model.joblib` | `DOC`, `feed`, `material`, and 42 signal statistics (six signals × seven statistics) | Case-held-out R² 0.44, MAE 0.13 mm |
| AI4I class-weighted Random Forest classifier | `models/ai4i_model.joblib` | Product type L/M/H, air/process temperature, rotational speed, torque, and tool wear | F1 0.716, PR-AUC 0.777 |

NASA feature order and signal statistics are defined in `src/nasa/features.py`; `src/nasa/load_data.py` loads the bundled `mill.mat` from `3. Milling/mill.zip`. The AI4I CSV is `ai4i2020.csv`. Both prediction pipelines and their feature schemas are reused as saved; this app does not retrain or alter either model.

The AI4I held-out confusion counts at the Maintain threshold were 48 failures caught, 20 missed, and 18 false alarms. Its cutoff is tuned using training-only out-of-fold predictions and is stored in the model bundle.

## Test saved models

From the activated environment at the repository root:

```powershell
python -m tests.check_models
```

This smoke test runs the AI4I model on deterministic healthy, borderline, and likely-failure inputs and checks the NASA model on bundled case 1, run 1. It does not retrain either model.

## Project layout

- `app.py` — Streamlit interface and demo presets.
- `src/model_loader.py` — validated, cached loading of saved bundles.
- `src/predict.py` — model prediction APIs, including batched NASA case predictions.
- `src/status.py` — configurable wear thresholds and shared status mapping.
- `src/nasa/features.py` — shared training/inference feature extraction.
- `models/` — supplied saved model bundles.
- `3. Milling/mill.zip`, `ai4i2020.csv` — bundled datasets.
- `tests/check_models.py` — saved-model smoke test.
- `DEMO_SCRIPT.md` — timed narration and click-by-click demo.

## Limitations

- NASA's dataset is small (167 runs across 16 cases), and its case-held-out performance varies. The regressor underpredicts high wear: measured values around 0.9–1.5 mm may be estimated around 0.4–0.6 mm.
- AI4I is synthetic and has no time dimension. Tool wear is an input feature, not a forecast of remaining life.
- Status thresholds are illustrative and require expert validation for a real machine.
- Predictions are not a substitute for inspection, maintenance procedures, or safety controls.

## Assumptions and verification

- The bundled NASA archive contains one `mill.mat`; the existing loader validates the fields and data layout.
- An uploaded sensor CSV uses the six exact signal column names listed above, with each row representing a sample; no VB ground truth is expected for an upload.
- Material code options are taken from the bundled NASA dataset. The user-editable depth/feed values are checked as positive numeric inputs.
- The AI4I cutoff and NASA wear boundaries were read from the existing saved artifact and code, respectively. Model metrics and limitations are reported from the project's existing evaluation results and model documentation; no new model training or independent expert validation was performed.

## AI tools used

In addition to debugging code with Microsoft Copilot, we used AI assistance to help draft, edit, and organize sections of this report, and our team reviewed and revised all text to ensure it accurately reflects our implementation, results, and understanding.


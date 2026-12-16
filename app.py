"""Streamlit demo for the independent AI4I failure and NASA wear models."""

from __future__ import annotations

from datetime import datetime
import hashlib
from io import BytesIO
from math import isclose
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.nasa.features import build_feature_table
from src.nasa.load_data import SIGNAL_FIELDS, load_nasa_data
from src.predict import (
    extract_features_from_signals,
    load_models,
    predict_failure,
    predict_wear,
    predict_wear_batch,
)
from src.status import WEAR_REPLACE_THRESHOLD_MM, WEAR_WATCH_THRESHOLD_MM

# This matches the validation-tuned Maintain cutoff saved with ai4i_model.joblib.
FAILURE_MAINTAIN_THRESHOLD = 0.26666666666666666

FAILURE_EXAMPLES = {
    "Healthy": {
        "type": "M",
        "air_temp_k": 298.1,
        "process_temp_k": 308.6,
        "rot_speed_rpm": 1551,
        "torque_nm": 42.8,
        "tool_wear_min": 0,
    },
    "Borderline": {
        "type": "L",
        "air_temp_k": 302.3,
        "process_temp_k": 311.0,
        "rot_speed_rpm": 1329,
        "torque_nm": 51.5,
        "tool_wear_min": 154,
    },
    "Likely failure": {
        "type": "M",
        "air_temp_k": 297.4,
        "process_temp_k": 308.8,
        "rot_speed_rpm": 1325,
        "torque_nm": 62.4,
        "tool_wear_min": 204,
    },
}

STATUS_COLORS = {
    "OK": "#16794b",
    "Watch": "#9a5b00",
    "Maintain": "#b42318",
    "Replace": "#b42318",
    "Awaiting predictions": "#475467",
}

st.set_page_config(
    page_title="Predictive Maintenance | Milling",
    page_icon="⚙️",
    layout="wide",
)
st.markdown(
    """
    <style>
    .block-container { max-width: 1440px; padding-top: 1.5rem; }
    h1 { font-size: 2.45rem !important; color: #102a43; }
    h2, h3 { color: #16324f; }
    [data-testid="stMetricValue"] { font-size: 2rem; }
    .status-badge {
        display: inline-block; border-radius: 999px; padding: 0.35rem 0.9rem;
        color: #fff; font-size: 1.05rem; font-weight: 750; letter-spacing: 0.02em;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_model_bundles() -> tuple[dict[str, object], dict[str, object]]:
    """Load both artifacts once at app startup and verify the configured cutoff."""
    ai4i_bundle, nasa_bundle = load_models()
    try:
        saved_threshold = float(ai4i_bundle["maintain_threshold"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("AI4I model bundle has no valid Maintain threshold.") from error
    if not isclose(saved_threshold, FAILURE_MAINTAIN_THRESHOLD, abs_tol=1e-12):
        raise ValueError(
            "The AI4I Maintain threshold in app.py does not match the saved model."
        )
    return ai4i_bundle, nasa_bundle


@st.cache_data(show_spinner="Loading bundled NASA milling runs...")
def get_nasa_data() -> tuple[pd.DataFrame, dict[str, list[np.ndarray]]]:
    """Load NASA metadata and row-aligned raw signals once."""
    return load_nasa_data()


@st.cache_data(show_spinner="Building NASA run features...")
def get_nasa_feature_table(case: int) -> pd.DataFrame:
    """Build features for one case with the exact training feature builder."""
    metadata, signals = get_nasa_data()
    selected_rows = metadata.loc[metadata["case"] == case]
    original_indices = selected_rows.index.tolist()
    case_signals = {
        name: [signals[name][index] for index in original_indices]
        for name in SIGNAL_FIELDS
    }
    return build_feature_table(selected_rows.reset_index(drop=True), case_signals)


@st.cache_data(show_spinner=False)
def get_case_predictions(case: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Return measured and model-estimated wear across every run in a case."""
    rows = get_nasa_feature_table(case)
    case_rows = rows.loc[rows["case"] == case].sort_values("run").reset_index(drop=True)
    return case_rows, predict_wear_batch(case_rows)


def show_status_badge(status: str) -> None:
    """Render a high-contrast, text-labeled status badge."""
    color = STATUS_COLORS.get(status, STATUS_COLORS["Awaiting predictions"])
    st.markdown(
        f'<span class="status-badge" style="background:{color}">{status}</span>',
        unsafe_allow_html=True,
    )


def failure_status(probability: float) -> str:
    """Apply the midterm's named Maintain cutoff for the panel's binary badge."""
    return "Maintain" if probability >= FAILURE_MAINTAIN_THRESHOLD else "OK"


def overall_status(
    failure_result: dict[str, Any] | None,
    wear_result: dict[str, Any] | None,
    maintenance_history: list[dict[str, str]] | None = None,
) -> str:
    """Select the more severe status across the two independent predictions."""
    statuses = []
    if failure_result is not None:
        statuses.append(failure_status(float(failure_result["probability"])))
    if wear_result is not None:
        statuses.append(str(wear_result["status"]))
    if maintenance_history:
        statuses.extend(finding["status"] for finding in maintenance_history)
    rank = {"OK": 0, "Watch": 1, "Maintain": 2, "Replace": 3}
    return max(statuses, key=rank.__getitem__) if statuses else "Awaiting predictions"


def record_maintenance_finding(source: str, status: str, summary: str) -> None:
    """Keep action-required predictions visible for this app session."""
    history = st.session_state.setdefault("maintenance_history", [])
    history.append(
        {
            "timestamp": datetime.now().astimezone().strftime("%H:%M:%S"),
            "source": source,
            "status": status,
            "summary": summary,
        }
    )


def fill_failure_example() -> None:
    """Load the selected deterministic AI4I preset into the form."""
    selected = st.session_state.get("failure_example")
    values = FAILURE_EXAMPLES.get(selected)
    if values:
        for key, value in values.items():
            st.session_state[f"failure_{key}"] = value
        st.session_state.pop("failure_result", None)


st.title("Predictive Maintenance for Milling Machines")
st.caption("CS 598 · Stevens · Live demonstration")

try:
    get_model_bundles()
except (FileNotFoundError, ValueError, OSError, ImportError, AttributeError, EOFError) as error:
    st.error(f"Could not load the saved models. Check the model files and dependencies. {error}")
    st.stop()

with st.container(border=True):
    st.subheader("Overall machine status")
    failure_result = st.session_state.get("failure_result")
    wear_result = st.session_state.get("wear_result")
    maintenance_history = st.session_state.get("maintenance_history", [])
    combined_status = overall_status(failure_result, wear_result, maintenance_history)
    status_col, detail_col = st.columns((1, 4))
    with status_col:
        show_status_badge(combined_status)
    with detail_col:
        if combined_status == "Awaiting predictions":
            st.write("Run either model to populate this summary.")
        else:
            parts = []
            if failure_result is not None:
                parts.append(f"AI4I: {failure_status(float(failure_result['probability']))}")
            if wear_result is not None:
                case_run = st.session_state.get("wear_result_location", "selected run")
                parts.append(f"NASA: {wear_result['status']} ({case_run})")
            if parts:
                st.write(" · ".join(parts))
            else:
                st.write("Retained from a previous maintenance finding.")
    if maintenance_history:
        st.markdown("**Maintenance findings retained this session**")
        for finding in reversed(maintenance_history):
            st.write(
                f"{finding['timestamp']} · {finding['source']} · {finding['status']} — "
                f"{finding['summary']}"
            )
        st.caption("Only AI4I Maintain and NASA Replace findings are retained.")
    st.info(
        "These models use separate datasets and are not linked: AI4I estimates machine-failure "
        "risk from operating readings; NASA estimates milling-tool wear from sensor signals."
    )

ai4i_tab, nasa_tab = st.tabs(("Machine failure · AI4I", "Tool wear · NASA"))

with ai4i_tab:
    st.subheader("Estimate machine-failure probability")
    st.write(
        "Enter the six operating inputs, or load a preset for a quick, repeatable demo."
    )

    defaults = FAILURE_EXAMPLES["Healthy"]
    for key, value in defaults.items():
        state_key = f"failure_{key}"
        if state_key not in st.session_state:
            st.session_state[state_key] = value
    if "failure_example" not in st.session_state:
        st.session_state["failure_example"] = "Choose an example"
    st.selectbox(
        "Load example",
        ("Choose an example", *FAILURE_EXAMPLES.keys()),
        key="failure_example",
        on_change=fill_failure_example,
    )

    with st.form("failure_form"):
        type_col, air_col, process_col = st.columns(3)
        with type_col:
            st.selectbox("Product type", ("L", "M", "H"), key="failure_type")
        with air_col:
            st.number_input(
                "Air temperature (K)",
                min_value=295.0,
                max_value=305.0,
                step=0.1,
                key="failure_air_temp_k",
            )
        with process_col:
            st.number_input(
                "Process temperature (K)",
                min_value=305.0,
                max_value=314.0,
                step=0.1,
                key="failure_process_temp_k",
            )

        speed_col, torque_col, tool_wear_col = st.columns(3)
        with speed_col:
            st.number_input(
                "Rotational speed (rpm)",
                min_value=1100,
                max_value=2900,
                step=10,
                key="failure_rot_speed_rpm",
            )
        with torque_col:
            st.number_input(
                "Torque (Nm)",
                min_value=3.0,
                max_value=77.0,
                step=0.1,
                key="failure_torque_nm",
            )
        with tool_wear_col:
            st.number_input(
                "Tool wear (min)",
                min_value=0,
                max_value=255,
                step=1,
                key="failure_tool_wear_min",
            )
        failure_submitted = st.form_submit_button("Predict failure", type="primary")

    if failure_submitted:
        readings = {
            "type": st.session_state["failure_type"],
            "air_temp_k": st.session_state["failure_air_temp_k"],
            "process_temp_k": st.session_state["failure_process_temp_k"],
            "rot_speed_rpm": st.session_state["failure_rot_speed_rpm"],
            "torque_nm": st.session_state["failure_torque_nm"],
            "tool_wear_min": st.session_state["failure_tool_wear_min"],
        }
        if readings["process_temp_k"] <= readings["air_temp_k"]:
            st.error("Process temperature must be higher than air temperature.")
        else:
            try:
                prediction = predict_failure(readings)
                st.session_state["failure_result"] = prediction
                if prediction["status"] == "Maintain":
                    record_maintenance_finding(
                        "AI4I",
                        "Maintain",
                        f"Failure probability {float(prediction['probability']):.1%}",
                    )
                st.rerun()
            except (FileNotFoundError, ValueError, OSError, ImportError) as error:
                st.error(f"Could not calculate failure risk: {error}")

    failure_result = st.session_state.get("failure_result")
    if failure_result:
        probability = float(failure_result["probability"])
        panel_status = failure_status(probability)
        result_col, threshold_col = st.columns((1, 2))
        with result_col:
            st.metric("Failure probability", f"{probability:.1%}")
            show_status_badge(panel_status)
        with threshold_col:
            st.write("**Probability relative to the Maintain cutoff**")
            st.progress(min(max(probability, 0.0), 1.0))
            st.caption(
                f"Maintain at ≥ {FAILURE_MAINTAIN_THRESHOLD:.2%}. "
                "The saved model also has an intermediate Watch band below this cutoff."
            )
        if panel_status == "Maintain":
            st.error(
                "MAINTAIN ALERT — Risk crossed the Maintain threshold. "
                "Schedule a maintenance inspection."
            )

with nasa_tab:
    st.subheader("Estimate flank wear from a NASA milling run")
    st.caption(
        "Configurable demo thresholds: Watch ≥ "
        f"{WEAR_WATCH_THRESHOLD_MM:.2f} mm · Replace ≥ "
        f"{WEAR_REPLACE_THRESHOLD_MM:.2f} mm."
    )

    try:
        nasa_metadata, nasa_signals = get_nasa_data()
    except (FileNotFoundError, ValueError, OSError, ImportError) as error:
        st.error(f"Could not load NASA milling data: {error}")
    else:
        cases = sorted(int(value) for value in nasa_metadata["case"].unique())
        case = st.selectbox(
            "NASA case",
            cases,
            index=cases.index(1) if 1 in cases else 0,
            format_func=lambda value: f"Case {value}",
        )
        case_rows = nasa_metadata.loc[nasa_metadata["case"] == case]
        runs = [int(value) for value in case_rows["run"].tolist()]
        run = st.selectbox(
            "Run",
            runs,
            index=runs.index(1) if case == 1 and 1 in runs else 0,
            format_func=lambda value: f"Run {value}",
            key=f"nasa_run_case_{case}",
        )
        row_indices = case_rows.index[case_rows["run"] == run]
        selected_index = int(row_indices[0])
        selected_run = nasa_metadata.iloc[selected_index]
        material_codes = sorted(int(value) for value in nasa_metadata["material"].unique())
        material_default = int(selected_run["material"])

        input_col, upload_col = st.columns((1, 1))
        with input_col:
            doc = st.number_input(
                "Depth of cut",
                min_value=0.01,
                max_value=10.0,
                value=float(selected_run["DOC"]),
                step=0.05,
                key=f"nasa_doc_{case}_{run}",
            )
            feed = st.number_input(
                "Feed",
                min_value=0.01,
                max_value=10.0,
                value=float(selected_run["feed"]),
                step=0.05,
                key=f"nasa_feed_{case}_{run}",
            )
            material = st.selectbox(
                "Material code",
                material_codes,
                index=material_codes.index(material_default),
                key=f"nasa_material_{case}_{run}",
            )
        with upload_col:
            sensor_csv = st.file_uploader(
                "Optional sensor CSV",
                type=("csv",),
                help=(
                    "One raw sample per row. Include these six signal columns: "
                    + ", ".join(SIGNAL_FIELDS)
                ),
                key="nasa_sensor_csv",
            )
            if sensor_csv is None:
                st.caption(
                    f"Using bundled real signals for Case {case}, Run {run}. "
                    "Upload a CSV to estimate a different run."
                )
            else:
                st.caption("Uploaded signal data replaces the selected bundled run's signals.")

        run_label = "Estimate uploaded CSV" if sensor_csv is not None else "Run NASA example"
        if st.button(run_label, type="primary"):
            try:
                if sensor_csv is None:
                    raw_signals = {
                        name: nasa_signals[name][selected_index] for name in SIGNAL_FIELDS
                    }
                else:
                    uploaded_frame = pd.read_csv(BytesIO(sensor_csv.getvalue()))
                    missing_signals = set(SIGNAL_FIELDS) - set(uploaded_frame.columns)
                    if missing_signals:
                        raise ValueError(
                            "CSV is missing signal columns: "
                            + ", ".join(sorted(missing_signals))
                        )
                    raw_signals = {
                        name: uploaded_frame[name].to_numpy(dtype=float)
                        for name in SIGNAL_FIELDS
                    }
                features = extract_features_from_signals(raw_signals)
                features.update(
                    {"DOC": float(doc), "feed": float(feed), "material": float(material)}
                )
                prediction = predict_wear(features)
                st.session_state["wear_result"] = prediction
                source_name = "uploaded CSV" if sensor_csv is not None else f"Case {case}, Run {run}"
                st.session_state["wear_result_location"] = source_name
                st.session_state["wear_result_index"] = selected_index
                st.session_state["wear_result_case"] = case
                st.session_state["wear_result_upload_digest"] = (
                    hashlib.sha256(sensor_csv.getvalue()).hexdigest()
                    if sensor_csv is not None
                    else None
                )
                if prediction["status"] == "Replace":
                    record_maintenance_finding(
                        f"NASA · {source_name}",
                        "Replace",
                        f"Estimated flank wear {float(prediction['vb_estimate']):.3f} mm",
                    )
                st.rerun()
            except (
                FileNotFoundError,
                ValueError,
                TypeError,
                OSError,
                UnicodeDecodeError,
                pd.errors.ParserError,
            ) as error:
                st.error(f"Could not calculate flank wear. Check the inputs and CSV: {error}")

        current_wear_result = st.session_state.get("wear_result")
        if sensor_csv is not None:
            is_current_run = (
                current_wear_result is not None
                and st.session_state.get("wear_result_upload_digest")
                == hashlib.sha256(sensor_csv.getvalue()).hexdigest()
            )
        else:
            is_current_run = (
                current_wear_result is not None
                and st.session_state.get("wear_result_index") == selected_index
                and st.session_state.get("wear_result_case") == case
            )
        if is_current_run:
            result_col, measured_col, status_col = st.columns(3)
            with result_col:
                st.metric("Estimated flank wear", f"{current_wear_result['vb_estimate']:.3f} mm")
            with measured_col:
                measured_vb = selected_run["VB"] if sensor_csv is None else np.nan
                if pd.notna(measured_vb):
                    st.metric("Measured flank wear", f"{float(measured_vb):.3f} mm")
                else:
                    st.metric(
                        "Measured flank wear",
                        "Not available",
                        help="No measured VB is bundled for an uploaded sensor CSV.",
                    )
            with status_col:
                st.write("**Tool status**")
                show_status_badge(current_wear_result["status"])

            if current_wear_result["status"] == "Replace":
                st.error(
                    "REPLACE ALERT — Estimated wear crossed the replacement threshold. "
                    "Schedule tool replacement."
                )
            elif current_wear_result["status"] == "Watch":
                st.warning(
                    "WATCH ALERT — Inspect the tool and monitor wear progression."
                )

            summary_col, reason_col = st.columns((1, 2))
            with summary_col:
                st.markdown("#### Tool condition summary")
                st.write(f"**Tool condition:** {current_wear_result['status']}")
                st.write(
                    "**Maintenance required:** "
                    + ("Yes — schedule tool replacement." if current_wear_result["status"] == "Replace" else "No immediate replacement.")
                )
            with reason_col:
                if current_wear_result["status"] == "Replace":
                    reason = "The estimate is at or above the configurable replacement boundary."
                elif current_wear_result["status"] == "Watch":
                    reason = "The estimate has crossed the watch boundary; inspect and monitor the tool."
                else:
                    reason = "The estimate is below the configurable watch boundary."
                st.write("**Reason:** " + reason)

        selected_signal = st.selectbox(
            "Sensor signal to chart",
            ("vib_spindle", "vib_table", "smcAC", "smcDC", "AE_table", "AE_spindle"),
            format_func=lambda value: {
                "vib_spindle": "Spindle vibration",
                "vib_table": "Table vibration",
                "smcAC": "Spindle motor AC current",
                "smcDC": "Spindle motor DC current",
                "AE_table": "Table acoustic emission",
                "AE_spindle": "Spindle acoustic emission",
            }[value],
        )
        try:
            case_plot_rows, predicted_wear = get_case_predictions(case)
        except (FileNotFoundError, ValueError, OSError, ImportError) as error:
            st.error(f"Could not build the wear progression chart: {error}")
        else:
            chart_col, progress_col = st.columns(2)
            with chart_col:
                st.markdown(f"#### {selected_signal} · selected run")
                signal_values = np.asarray(
                    nasa_signals[selected_signal][selected_index], dtype=float
                )
                stride = max(1, int(np.ceil(signal_values.size / 1500)))
                signal_frame = pd.DataFrame(
                    {
                        "Sample": np.arange(0, signal_values.size, stride),
                        "Amplitude": signal_values[::stride],
                    }
                )
                fig, axis = plt.subplots(figsize=(7.2, 4.0))
                axis.plot(signal_frame["Sample"], signal_frame["Amplitude"], color="#1565c0", linewidth=1)
                axis.set_xlabel("Sample")
                axis.set_ylabel("Signal amplitude")
                axis.grid(True, alpha=0.22)
                fig.tight_layout()
                st.pyplot(fig, width="stretch")
                plt.close(fig)

            with progress_col:
                st.markdown(f"#### Wear progression · Case {case}")
                fig, axis = plt.subplots(figsize=(7.2, 4.0))
                axis.plot(
                    case_plot_rows["run"],
                    case_plot_rows["VB"],
                    marker="o",
                    linewidth=1.8,
                    color="#1565c0",
                    label="Measured VB",
                )
                axis.plot(
                    case_plot_rows["run"],
                    predicted_wear,
                    marker="s",
                    linestyle="--",
                    linewidth=1.8,
                    color="#e67e22",
                    label="Predicted VB",
                )
                axis.axhline(
                    WEAR_REPLACE_THRESHOLD_MM,
                    color="#b42318",
                    linestyle=":",
                    linewidth=2,
                    label=f"Replace · {WEAR_REPLACE_THRESHOLD_MM:.2f} mm",
                )
                axis.axvline(run, color="#475467", alpha=0.35, linestyle="--")
                axis.set_xlabel("Run")
                axis.set_ylabel("Flank wear VB (mm)")
                axis.grid(True, alpha=0.22)
                axis.legend(loc="best", frameon=False)
                fig.tight_layout()
                st.pyplot(fig, width="stretch")
                plt.close(fig)

with st.expander("About these predictions"):
    model_col, limitation_col = st.columns(2)
    with model_col:
        st.markdown("**NASA milling tool wear**")
        st.write(
            "Random Forest regressor · held-out-case R² 0.44 · MAE 0.13 mm. "
            "Each signal is summarized with the same seven statistics used in training."
        )
        st.markdown("**AI4I 2020 machine failure**")
        st.write(
            "Class-weighted Random Forest classifier · held-out F1 0.716 · PR-AUC 0.777. "
            "At the Maintain cutoff: 48 failures caught, 20 missed, and 18 false alarms."
        )
    with limitation_col:
        st.markdown("**Limitations and responsible use**")
        st.write(
            "NASA underpredicts high measured wear (0.9–1.5 mm cases may be estimated "
            "around 0.4–0.6 mm). AI4I is synthetic data. Thresholds are illustrative and "
            "need expert validation; these outputs are not safety controls or maintenance orders."
        )
        st.caption(
            "The NASA wear model and AI4I failure model use different datasets and are not linked."
        )

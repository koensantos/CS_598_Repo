"""Streamlit demo for the AI4I failure and NASA milling wear models."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.nasa.load_data import SIGNAL_FIELDS, load_nasa_data
from src.predict import (
    extract_features_from_signals,
    predict_failure,
    predict_wear,
)


st.set_page_config(
    page_title="Predictive Maintenance Demo",
    page_icon="⚙️",
    layout="wide",
)


@st.cache_data(show_spinner="Loading NASA milling runs...")
def get_nasa_data() -> tuple[pd.DataFrame, dict[str, list[Any]]]:
    """Load NASA metadata and raw run signals once per Streamlit data cache."""
    return load_nasa_data()


@st.cache_resource
def get_prediction_functions() -> tuple[Any, Any, Any]:
    """Cache backend prediction services; backend caches model bundles on first use."""
    return predict_failure, predict_wear, extract_features_from_signals


def show_status_badge(status: str, colors: dict[str, str]) -> None:
    """Render a colored status badge while also showing its text accessibly."""
    color = colors.get(status, "#555555")
    st.markdown(
        f'<span style="background-color:{color}; color:white; padding:0.35em 0.8em; '
        f'border-radius:0.5em; font-weight:700;">{status}</span>',
        unsafe_allow_html=True,
    )
    st.write(f"**Status: {status}**")


st.title("Predictive Maintenance for Milling Machines")
st.write(
    "Explore AI4I machine-failure risk and estimate tool wear from NASA milling runs."
)

with st.sidebar:
    st.header("About")
    st.write("**AI4I 2020 Predictive Maintenance Dataset**")
    st.write("**NASA/UC Berkeley Milling Data Set**")
    st.caption("AI4I is synthetic; NASA is a small lab dataset.")

failure_tab, wear_tab = st.tabs(("Machine failure (AI4I)", "Tool wear (NASA)"))

with failure_tab:
    st.subheader("Estimate machine-failure risk")
    for key, value in {
        "failure_type": "L",
        "failure_air_temp": 300.0,
        "failure_process_temp": 310.0,
        "failure_rot_speed": 1500,
        "failure_torque": 40.0,
        "failure_tool_wear": 100,
    }.items():
        if key not in st.session_state:
            st.session_state[key] = value

    def fill_failure_example(
        product_type: str,
        air_temp: float,
        process_temp: float,
        speed: int,
        torque: float,
        wear: int,
    ) -> None:
        """Fill the AI4I widgets with a documented demo scenario."""
        st.session_state.update(
            {
                "failure_type": product_type,
                "failure_air_temp": air_temp,
                "failure_process_temp": process_temp,
                "failure_rot_speed": speed,
                "failure_torque": torque,
                "failure_tool_wear": wear,
            }
        )
        st.session_state.pop("failure_result", None)

    example_col1, example_col2, _ = st.columns((1, 1, 4))
    with example_col1:
        st.button(
            "Healthy example",
            on_click=fill_failure_example,
            args=("M", 298.0, 308.0, 1500, 40.0, 50),
            use_container_width=True,
        )
    with example_col2:
        st.button(
            "High-risk example",
            on_click=fill_failure_example,
            args=("L", 303.0, 312.0, 1300, 65.0, 215),
            use_container_width=True,
        )

    with st.form("failure_form"):
        type_col, air_col, process_col = st.columns(3)
        with type_col:
            st.selectbox("Type", ("L", "M", "H"), key="failure_type")
        with air_col:
            st.number_input(
                "Air temperature (K)",
                min_value=295.0,
                max_value=305.0,
                step=0.1,
                key="failure_air_temp",
            )
        with process_col:
            st.number_input(
                "Process temperature (K)",
                min_value=305.0,
                max_value=314.0,
                step=0.1,
                key="failure_process_temp",
            )

        speed_col, torque_col, wear_col = st.columns(3)
        with speed_col:
            st.number_input(
                "Rotational speed (rpm)",
                min_value=1100,
                max_value=2900,
                step=10,
                key="failure_rot_speed",
            )
        with torque_col:
            st.number_input(
                "Torque (Nm)",
                min_value=3.0,
                max_value=77.0,
                step=0.1,
                key="failure_torque",
            )
        with wear_col:
            st.number_input(
                "Tool wear (min)",
                min_value=0,
                max_value=255,
                step=1,
                key="failure_tool_wear",
            )
        submitted = st.form_submit_button("Predict", type="primary")

    if submitted:
        readings = {
            "type": st.session_state["failure_type"],
            "air_temp_k": st.session_state["failure_air_temp"],
            "process_temp_k": st.session_state["failure_process_temp"],
            "rot_speed_rpm": st.session_state["failure_rot_speed"],
            "torque_nm": st.session_state["failure_torque"],
            "tool_wear_min": st.session_state["failure_tool_wear"],
        }
        try:
            failure_predictor, _, _ = get_prediction_functions()
            st.session_state["failure_result"] = failure_predictor(readings)
        except FileNotFoundError as error:
            st.error(f"The AI4I model file is missing. Train it first. Details: {error}")
        except Exception as error:
            st.error(f"Could not calculate the failure prediction: {error}")

    result = st.session_state.get("failure_result")
    if result:
        probability = float(result["probability"])
        result_col, gauge_col = st.columns((1, 2))
        with result_col:
            st.metric("Failure probability", f"{probability:.1%}")
            show_status_badge(
                result["status"],
                {"OK": "#218838", "Watch": "#b7791f", "Maintain": "#c53030"},
            )
        with gauge_col:
            st.write("**Relative failure probability**")
            st.progress(min(max(probability, 0.0), 1.0))

with wear_tab:
    st.subheader("Estimate flank wear from a NASA milling run")
    st.caption(
        "VB under 0.2 mm is OK, 0.2 to 0.3 mm is Watch, and 0.3 mm or above is Replace."
    )
    try:
        nasa_metadata, nasa_signals = get_nasa_data()
    except Exception as error:
        st.error(f"Could not load the NASA milling data: {error}")
    else:
        cases = sorted(nasa_metadata["case"].unique())
        case = st.selectbox("Case", cases, format_func=lambda value: f"Case {int(value)}")
        case_rows = nasa_metadata.loc[nasa_metadata["case"] == case]
        run_col, _ = st.columns((1, 2))
        with run_col:
            run = st.selectbox(
                "Run",
                case_rows["run"].tolist(),
                format_func=lambda value: f"Run {int(value)}",
            )
        selected_index = int(
            case_rows.index[case_rows["run"] == run][0]
        )
        selected_run = nasa_metadata.iloc[selected_index]

        if st.button("Predict tool wear", type="primary"):
            try:
                _, wear_predictor, feature_extractor = get_prediction_functions()
                raw_signals = {
                    name: nasa_signals[name][selected_index] for name in SIGNAL_FIELDS
                }
                features = feature_extractor(raw_signals)
                features.update(
                    {
                        "DOC": float(selected_run["DOC"]),
                        "feed": float(selected_run["feed"]),
                        "material": float(selected_run["material"]),
                    }
                )
                st.session_state["wear_result"] = wear_predictor(features)
                st.session_state["wear_result_index"] = selected_index
            except FileNotFoundError as error:
                st.error(f"The NASA model file is missing. Train it first. Details: {error}")
            except Exception as error:
                st.error(f"Could not calculate the wear prediction: {error}")

        result = st.session_state.get("wear_result")
        if result and st.session_state.get("wear_result_index") == selected_index:
            result_col, detail_col = st.columns((1, 2))
            with result_col:
                st.metric("Estimated VB", f"{result['vb_estimate']:.3f} mm")
                show_status_badge(
                    result["status"],
                    {"OK": "#218838", "Watch": "#b7791f", "Replace": "#c53030"},
                )
            with detail_col:
                measured_vb = selected_run["VB"]
                if pd.notna(measured_vb):
                    st.metric("Measured VB", f"{float(measured_vb):.3f} mm")
                else:
                    st.info("Measured VB is not available for this run.")

        chart_rows = case_rows.sort_values("run")
        fig, axis = plt.subplots(figsize=(9, 4))
        axis.plot(
            chart_rows["run"],
            chart_rows["VB"],
            marker="o",
            linewidth=1.5,
            label="Measured VB",
        )
        if pd.notna(selected_run["VB"]):
            axis.scatter(
                [run],
                [selected_run["VB"]],
                color="#d62728",
                s=90,
                zorder=3,
                label="Selected run (measured)",
            )
        result = st.session_state.get("wear_result")
        if result and st.session_state.get("wear_result_index") == selected_index:
            axis.scatter(
                [run],
                [result["vb_estimate"]],
                marker="D",
                color="#2ca02c",
                s=70,
                zorder=4,
                label="Selected run (estimated)",
            )
        axis.set_xlabel("Run")
        axis.set_ylabel("VB (mm)")
        axis.set_title(f"Measured flank wear — Case {int(case)}")
        axis.grid(True, alpha=0.25)
        axis.legend()
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

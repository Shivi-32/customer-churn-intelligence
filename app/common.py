import sys
import json
import joblib

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import MODELS_DIR, FIGURES_DIR
from src.data import load_raw, clean
from src.segmentation import assign_segments

REPORTS_DIR = ROOT / "reports"
V2_REPORTS_DIR = REPORTS_DIR / "optimization_v2"


@st.cache_data
def load_dataset():
    return clean(load_raw())


@st.cache_resource
def load_model():

    model_path = (
        MODELS_DIR
        / "optimized_v2"
        / "calibrated_model.joblib"
    )

    if not model_path.exists():
        raise FileNotFoundError("Calibrated V2 model not found.")

    return joblib.load(model_path)


def resolve_report(filename):

    candidates = [
        REPORTS_DIR / filename,
        V2_REPORTS_DIR / filename
    ]

    for path in candidates:
        if path.exists():
            return path

    raise FileNotFoundError(
        f"Report not found: {filename}"
    )


@st.cache_data
def load_json(filename):

    path = resolve_report(filename)

    with open(path, encoding="utf-8") as file:
        return json.load(file)


@st.cache_data
def load_csv(filename):

    path = resolve_report(filename)

    return pd.read_csv(path)


def load_threshold():

    path = (
        MODELS_DIR
        / "optimized_v2"
        / "threshold_config.json"
    )

    with open(path, encoding="utf-8") as file:
        return json.load(file)


def load_metadata():

    path = (
        MODELS_DIR
        / "optimized_v2"
        / "final_metadata.json"
    )

    with open(path, encoding="utf-8") as file:
        return json.load(file)


def load_figure(filename):

    path = FIGURES_DIR / filename

    return str(path) if path.exists() else None


def show_figure(filename, caption=None):

    path = load_figure(filename)

    if path:
        st.image(
            path,
            caption=caption,
            use_container_width=True
        )
    else:
        st.warning(f"Visualization not found: {filename}")


def page_header(title, description):

    st.markdown(
        """
        <style>
        .block-container {
            max-width: 1450px;
            padding-top: 2rem;
            padding-bottom: 2rem;
        }

        h1 {
            font-size: 2.15rem;
            font-weight: 650;
            letter-spacing: -0.025em;
        }

        h2, h3 {
            font-weight: 600;
        }

        [data-testid="stMetric"] {
            border: 1px solid rgba(128, 128, 128, 0.20);
            padding: 14px 16px;
            border-radius: 10px;
        }
        </style>
        """,
        unsafe_allow_html=True
    )

    st.title(title)
    st.markdown(description)
    st.divider()


def calculate_churn_rate(df, column):

    result = (
        df.groupby(column, observed=False)["Churn"]
        .agg(["mean", "count"])
        .reset_index()
    )

    result["ChurnRate"] = result["mean"] * 100

    return result


def safe_percentage(value):
    return f"{value * 100:.2f}%"


def get_risk_label(probability, threshold):

    if probability >= threshold:
        return "High Risk"

    elif probability >= 0.10:
        return "Medium Risk"

    return "Low Risk"

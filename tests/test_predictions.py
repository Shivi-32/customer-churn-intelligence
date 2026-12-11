import json
import joblib

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

from src.config import (
    TARGET,
    ID_COL,
    RANDOM_STATE,
    MODELS_DIR,
    ROOT
)

from src.data import load_raw, clean

from src.segmentation import assign_segments


def test_threshold_is_valid():

    with open(
        MODELS_DIR / "threshold_config.json",
        encoding="utf-8"
    ) as file:

        config = json.load(file)

    threshold = config["threshold"]

    assert 0 <= threshold <= 1


def test_prediction_reproducibility():

    df = clean(load_raw())

    X = df.drop(
        columns=[TARGET, ID_COL],
        errors="ignore"
    )

    y = df[TARGET]

    _, X_test, _, _ = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE
    )

    pipeline = joblib.load(
        MODELS_DIR / "best_model.joblib"
    )

    saved_predictions = pd.read_csv(
        ROOT / "reports" / "test_predictions.csv"
    )

    reproduced = pipeline.predict_proba(
        X_test
    )[:, 1]

    np.testing.assert_allclose(
        reproduced,
        saved_predictions["churn_probability"].to_numpy(),
        rtol=1e-7,
        atol=1e-9
    )


def test_all_customers_receive_one_segment():

    segments = pd.read_csv(
        ROOT / "reports" / "customer_segments.csv"
    )

    assert len(segments) == 1409

    assert segments["CustomerSegment"].notna().all()

    assert segments["customerID"].is_unique

    assert segments["CustomerSegment"].nunique() == 5


def test_segment_assignment_is_independent_of_actual_outcome():

    customer = pd.DataFrame({

        "tenure": [5],

        "Contract": ["Month-to-month"],
            "TechSupport": ["No"],

        "ActualChurn": [0]

    })

    probability = np.array([0.85])

    first = assign_segments(
        customer,
        probability,
        0.388
    )

    customer["ActualChurn"] = 1

    second = assign_segments(
        customer,
        probability,
        0.388
    )

    assert (
        first["CustomerSegment"].iloc[0]
        ==
        second["CustomerSegment"].iloc[0]
    )

    assert (
        first["CustomerSegment"].iloc[0]
        ==
        "High Risk - Early Tenure"
    )

def test_v2_risk_categories_are_ordered():

    customer = pd.DataFrame({

        "tenure": [24, 24, 24],

        "Contract": [
            "Month-to-month",
            "Month-to-month",
            "Month-to-month"
        ],

        "TechSupport": ["No", "No", "No"]

    })

    probabilities = np.array([
        0.05,
        0.12,
        0.20
    ])

    result = assign_segments(
        customer,
        probabilities,
        0.173
    )

    assert result["CustomerSegment"].tolist() == [
        "Low Risk",
        "Medium Risk",
        "High Risk - Month-to-Month"
    ]

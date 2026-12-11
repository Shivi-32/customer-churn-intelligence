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


MEDIUM_RISK_THRESHOLD = 0.10


def assign_segments(df, probabilities, high_threshold):

    if not 0 <= MEDIUM_RISK_THRESHOLD < high_threshold <= 1:
        raise ValueError(
            "Risk thresholds must satisfy "
            "0 <= medium threshold < high threshold <= 1."
        )


    result = df.copy()

    result["ChurnProbability"] = probabilities

    high_risk = (
        result["ChurnProbability"] >= high_threshold
    )

    medium_risk = (
        (result["ChurnProbability"] >= MEDIUM_RISK_THRESHOLD)
        & (result["ChurnProbability"] < high_threshold)
    )

    early_tenure = result["tenure"] <= 12

    month_to_month = (
        result["Contract"] == "Month-to-month"
    )

    conditions = [
        high_risk & early_tenure,

        high_risk & ~early_tenure & month_to_month,

        high_risk,

        medium_risk
    ]

    choices = [
        "High Risk - Early Tenure",

        "High Risk - Month-to-Month",

        "High Risk - Other",

        "Medium Risk"
    ]

    result["CustomerSegment"] = np.select(
        conditions,
        choices,
        default="Low Risk"
    )

    # Additional transparent business indicators.

    result["IsNewCustomer"] = (
        result["tenure"] <= 12
    )

    result["IsMonthToMonth"] = (
        month_to_month
    )

    result["HasTechSupport"] = (
        result["TechSupport"] == "Yes"
    )

    # Suggested business actions.

    action_mapping = {

        "High Risk - Early Tenure":
            "Review onboarding experience and offer support",

        "High Risk - Month-to-Month":
            "Prioritize retention outreach and review contract concerns",

        "High Risk - Other":
            "Investigate individual churn factors",

        "Medium Risk":
            "Monitor engagement and service experience",

        "Low Risk":
            "Continue routine customer monitoring"
    }

    result["RecommendedAction"] = (
        result["CustomerSegment"]
        .map(action_mapping)
    )

    return result


def main():

    print("=" * 70)
    print("CUSTOMER CHURN - RULE-BASED CUSTOMER SEGMENTATION")
    print("=" * 70)

    reports_dir = ROOT / "reports"

    reports_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # -------------------------------------------------
    # 1. LOAD DATA
    # -------------------------------------------------

    df = clean(load_raw())

    X = df.drop(
        columns=[TARGET, ID_COL],
        errors="ignore"
    )

    y = df[TARGET].astype(int)

    # -------------------------------------------------
    # 2. RECREATE ORIGINAL TEST SPLIT
    # -------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE
    )

    # -------------------------------------------------
    # 3. LOAD FROZEN MODEL
    # -------------------------------------------------

    pipeline = joblib.load(
        MODELS_DIR / "best_model.joblib"
    )

    with open(
        MODELS_DIR / "threshold_config.json",
        encoding="utf-8"
    ) as file:

        threshold_config = json.load(file)

    high_threshold = float(
        threshold_config["threshold"]
    )

    # -------------------------------------------------
    # 4. GENERATE PREDICTIONS
    # -------------------------------------------------

    print("\n1. GENERATING CUSTOMER PREDICTIONS")

    probabilities = pipeline.predict_proba(
        X_test
    )[:, 1]

    # -------------------------------------------------
    # 5. PREPARE CUSTOMER RECORDS
    # -------------------------------------------------

    customer_data = df.loc[X_test.index].copy()

    # Actual churn is retained for retrospective
    # evaluation only. It is NOT used for segmentation.

    customer_data["ActualChurn"] = (
        y_test.to_numpy()
    )

    # -------------------------------------------------
    # 6. ASSIGN CUSTOMER SEGMENTS
    # -------------------------------------------------

    print("\n2. ASSIGNING CUSTOMER SEGMENTS")

    segmented = assign_segments(
        customer_data,
        probabilities,
        high_threshold
    )

    # -------------------------------------------------
    # 7. VALIDATE SEGMENT ASSIGNMENTS
    # -------------------------------------------------

    allowed_segments = {

        "High Risk - Early Tenure",

        "High Risk - Month-to-Month",

        "High Risk - Other",

        "Medium Risk",

        "Low Risk"
    }

    if segmented["CustomerSegment"].isna().any():

        raise ValueError("Some customers were not assigned a segment.")

    if not set(
        segmented["CustomerSegment"].unique()
    ).issubset(allowed_segments):

        raise ValueError("Unexpected segment found.")

    if len(segmented) != len(X_test):

        raise ValueError("Customer count mismatch.")

    if segmented[ID_COL].duplicated().any():

        raise ValueError("Duplicate customer IDs found.")

    print("All customers assigned exactly one segment.")
    print("Customer count:", len(segmented))

    # -------------------------------------------------
    # 8. CUSTOMER SEGMENT SUMMARY
    # -------------------------------------------------

    print("\n3. CUSTOMER SEGMENT SUMMARY")

    summary = (
        segmented.groupby("CustomerSegment")
        .agg(
            Customers=(ID_COL, "count"),

            AverageChurnProbability=(
                "ChurnProbability",
                "mean"
            ),

            ActualChurnRate=(
                "ActualChurn",
                "mean"
            )
        )
        .reset_index()
    )

    summary["CustomerShare"] = (
        summary["Customers"] / len(segmented) * 100
    )

    summary["AverageChurnProbability"] *= 100

    summary["ActualChurnRate"] *= 100

    summary = summary.round(2)

    print(
        summary.to_string(index=False)
    )

    # -------------------------------------------------
    # 9. SEGMENT DISTRIBUTION
    # -------------------------------------------------

    print("\n4. SEGMENT DISTRIBUTION")

    distribution = (
        segmented["CustomerSegment"]
        .value_counts()
    )

    print(distribution.to_string())

    # -------------------------------------------------
    # 10. HIGH-RISK CUSTOMER DETAILS
    # -------------------------------------------------

    print("\n5. TOP 10 HIGH-RISK CUSTOMERS")

    high_risk_customers = (
        segmented[
            segmented["ChurnProbability"] >= high_threshold
        ]
        .sort_values(
            "ChurnProbability",
            ascending=False
        )
    )

    display_columns = [
        ID_COL,
        "Contract",
        "tenure",
        "MonthlyCharges",
        "ChurnProbability",
        "CustomerSegment",
        "RecommendedAction"
    ]

    print(
        high_risk_customers[
            display_columns
        ]
        .head(10)
        .round(4)
        .to_string(index=False)
    )

    # -------------------------------------------------
    # 11. SAVE CUSTOMER SEGMENTS
    # -------------------------------------------------

    segmented.to_csv(
        reports_dir / "customer_segments.csv",
        index=False
    )

    summary.to_csv(
        reports_dir / "segment_summary.csv",
        index=False
    )

    # -------------------------------------------------
    # 12. SAVE RULE CONFIGURATION
    # -------------------------------------------------

    rules = {

        "classification_threshold": high_threshold,

        "medium_risk_threshold": MEDIUM_RISK_THRESHOLD,

        "segments": {

            "High Risk - Early Tenure":
                "Probability >= classification threshold and tenure <= 12 months",

            "High Risk - Month-to-Month":
                "Probability >= classification threshold, tenure > 12 months and month-to-month contract",

            "High Risk - Other":
                "Probability >= classification threshold and does not meet the previous priority rules",

            "Medium Risk":
                "Probability >= medium threshold and below classification threshold",

            "Low Risk":
                "Probability below medium threshold"

        },

        "segmentation_method": "Deterministic rule-based classification",

        "model": "Frozen XGBoost pipeline",

        "actual_churn_used_for_segmentation": False,

        "evaluation_population": "Held-out test partition"

    }

    with open(
        reports_dir / "segmentation_rules.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            rules,
            file,
            indent=4
        )

    # -------------------------------------------------
    # 13. FINAL SUMMARY
    # -------------------------------------------------

    print("\n6. SAVED ARTIFACTS")

    print("reports/customer_segments.csv")

    print("reports/segment_summary.csv")

    print("reports/segmentation_rules.json")

    print("\n" + "=" * 70)

    print("CUSTOMER SEGMENTATION COMPLETED")

    print("=" * 70)


if __name__ == "__main__":
    main()

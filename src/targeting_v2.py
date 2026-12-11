import json
import math

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.config import (
    ROOT,
    ID_COL
)

from src.data import load_raw, clean


CAPACITY_LEVELS = [0.10, 0.20, 0.30]

COST_FALSE_POSITIVE = 1.0

COST_FALSE_NEGATIVE = 5.0


def evaluate_targeting(
    y_true,
    probabilities,
    method,
    capacity
):

    ranking = pd.DataFrame({

        "actual": np.asarray(y_true),

        "probability": np.asarray(probabilities)

    })

    ranking = ranking.sort_values(
        "probability",
        ascending=False,
        kind="mergesort"
    ).reset_index(drop=True)

    total_customers = len(ranking)

    total_churners = int(
        ranking["actual"].sum()
    )

    if total_churners == 0:
        raise ValueError("No actual churners found.")

    number_to_contact = math.ceil(
        total_customers * capacity
    )

    selected = ranking.head(number_to_contact)

    true_positive = int(
        selected["actual"].sum()
    )

    false_positive = (
        number_to_contact - true_positive
    )

    false_negative = (
        total_churners - true_positive
    )

    precision_at_k = (
        true_positive / number_to_contact
    )

    recall_at_k = (
        true_positive / total_churners
    )

    overall_churn_rate = (
        total_churners / total_customers
    )

    lift_at_k = (
        precision_at_k / overall_churn_rate
    )

    random_expected_capture = (
        number_to_contact / total_customers
    )

    relative_cost = (
        false_positive * COST_FALSE_POSITIVE
        +
        false_negative * COST_FALSE_NEGATIVE
    )

    return {

        "method": method,

        "capacity": capacity,

        "total_customers": total_customers,

        "customers_contacted": number_to_contact,

        "actual_churners_total": total_churners,

        "churners_captured": true_positive,

        "false_positives": false_positive,

        "missed_churners": false_negative,

        "precision_at_k": precision_at_k,

        "recall_at_k": recall_at_k,

        "lift_at_k": lift_at_k,

        "random_expected_capture": random_expected_capture,

        "relative_business_cost": relative_cost

    }


def create_gain_curve(y_true, probabilities):

    ranking = pd.DataFrame({

        "actual": np.asarray(y_true),

        "probability": np.asarray(probabilities)

    }).sort_values(
        "probability",
        ascending=False,
        kind="mergesort"
    ).reset_index(drop=True)

    ranking["cumulative_customers"] = (
        np.arange(1, len(ranking) + 1)
        / len(ranking)
    )

    ranking["cumulative_churners"] = (
        ranking["actual"].cumsum()
        / ranking["actual"].sum()
    )

    return ranking


def main():

    print("=" * 75)

    print("OPTIMIZED V2 - BUSINESS CAPACITY TARGETING")

    print("=" * 75)

    # -------------------------------------------------
    # 1. LOAD NESTED OOF PREDICTIONS
    # -------------------------------------------------

    output_dir = (
        ROOT / "reports" / "optimization_v2"
    )

    figures_dir = (
        ROOT / "reports" / "figures"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    figures_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    oof_path = (
        output_dir / "calibration_oof_predictions_v2.csv"
    )

    if not oof_path.exists():

        raise FileNotFoundError(
            "Calibration OOF predictions not found."
        )

    oof = pd.read_csv(oof_path)

    required_columns = [
        "y_true",
        "uncalibrated",
        "sigmoid",
        "isotonic"
    ]

    for column in required_columns:

        if column not in oof.columns:

            raise ValueError(
                f"Missing OOF column: {column}"
            )

    y_true = oof["y_true"].to_numpy(dtype=int)

    methods = [
        "uncalibrated",
        "sigmoid",
        "isotonic"
    ]

    print("\n1. DATA INFORMATION")

    print("Customers:", len(y_true))

    print("Actual churners:", int(y_true.sum()))

    print(
        "Overall churn rate:",
        round(y_true.mean() * 100, 2),
        "%"
    )

    # -------------------------------------------------
    # 2. VERIFY PROBABILITIES
    # -------------------------------------------------

    predictions = {}

    for method in methods:

        probabilities = oof[method].to_numpy(
            dtype=float
        )

        if not np.isfinite(probabilities).all():

            raise ValueError(
                f"Invalid probabilities in {method}"
            )

        if (
            (probabilities < 0)
            |
            (probabilities > 1)
        ).any():

            raise ValueError(
                f"Invalid probability range in {method}"
            )

        predictions[method] = probabilities

    # -------------------------------------------------
    # 3. CAPACITY-BASED TARGETING
    # -------------------------------------------------

    print("\n2. CAPACITY-BASED CUSTOMER TARGETING")

    results = []

    for method in methods:

        for capacity in CAPACITY_LEVELS:

            result = evaluate_targeting(

                y_true,

                predictions[method],

                method,

                capacity

            )

            results.append(result)

    results_df = pd.DataFrame(results)

    print(
        results_df.round(4).to_string(index=False)
    )

    # -------------------------------------------------
    # 4. COMPARE METHODS AT EACH CAPACITY
    # -------------------------------------------------

    print("\n3. SIGMOID VS OTHER METHODS")

    for capacity in CAPACITY_LEVELS:

        subset = results_df[
            results_df["capacity"] == capacity
        ]

        print(
            f"\nContact capacity: {capacity * 100:.0f}%"
        )

        print(

            subset[[
                "method",
                "precision_at_k",
                "recall_at_k",
                "lift_at_k",
                "churners_captured",
                "relative_business_cost"
            ]]
            .round(4)
            .to_string(index=False)

        )

    # -------------------------------------------------
    # 5. CREATE CUMULATIVE GAINS CHART
    # -------------------------------------------------

    print("\n4. GENERATING CUMULATIVE GAINS CHART")

    plt.figure(figsize=(10, 7))

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Selection"
    )

    for method in methods:

        curve = create_gain_curve(
            y_true,
            predictions[method]
        )

        plt.plot(
            curve["cumulative_customers"],
            curve["cumulative_churners"],
            label=method
        )

    plt.xlabel(
        "Proportion of Customers Contacted"
    )

    plt.ylabel(
        "Proportion of Churners Captured"
    )

    plt.title(
        "V2 Customer Targeting - Cumulative Gains"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        figures_dir / "21_capacity_targeting_gains_v2.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # -------------------------------------------------
    # 6. CREATE CAPACITY COMPARISON CHART
    # -------------------------------------------------

    plt.figure(figsize=(10, 6))

    for method in methods:

        subset = results_df[
            results_df["method"] == method
        ]

        plt.plot(
            subset["capacity"] * 100,
            subset["recall_at_k"] * 100,
            marker="o",
            label=method
        )

    plt.xlabel("Customer Contact Capacity (%)")

    plt.ylabel("Percentage of Churners Captured (%)")

    plt.title(
        "Customer Contact Capacity vs Churn Capture"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        figures_dir / "22_capacity_recall_comparison_v2.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # -------------------------------------------------
    # 7. EXPORT TOP 20% SIGMOID-RANKED CUSTOMERS
    # -------------------------------------------------

    print("\n5. EXPORTING TOP 20% CUSTOMER TARGET LIST")

    df = clean(load_raw())

    # The training OOF predictions retain original row indices.

    nested_oof = pd.read_csv(
        output_dir / "nested_oof_predictions_v2.csv"
    )

    sigmoid_probabilities = predictions["sigmoid"]

    order = np.argsort(
        -sigmoid_probabilities,
        kind="stable"
    )

    number_to_contact = math.ceil(
        len(order) * 0.20
    )

    selected_positions = order[:number_to_contact]

    selected_indices = (
        nested_oof.iloc[selected_positions]["row_index"]
        .astype(int)
        .to_numpy()
    )

    selected_customers = df.loc[
        selected_indices
    ].copy()

    selected_customers["ChurnProbability"] = (
        sigmoid_probabilities[selected_positions]
    )

    selected_customers["PriorityRank"] = (
        np.arange(1, number_to_contact + 1)
    )

    selected_customers = selected_customers.sort_values(
        "PriorityRank"
    )

    # Actual churn is deliberately excluded from this
    # operational-style customer contact list.

    selected_customers = selected_customers.drop(
        columns=["Churn"],
        errors="ignore"
    )

    selected_customers.to_csv(
        output_dir / "top20_customer_target_list_v2.csv",
        index=False
    )

    print(
        "Customers in target list:",
        len(selected_customers)
    )

    print(
        selected_customers[[
            ID_COL,
            "ChurnProbability",
            "PriorityRank",
            "Contract",
            "tenure",
            "MonthlyCharges"
        ]].head(10).round(4).to_string(index=False)
    )

    # -------------------------------------------------
    # 8. SAVE RESULTS
    # -------------------------------------------------

    results_df.to_csv(
        output_dir / "capacity_targeting_results_v2.csv",
        index=False
    )

    summary = {

        "method": "Out-of-fold probability ranking",

        "preferred_calibration": "sigmoid",

        "capacity_levels": CAPACITY_LEVELS,

        "false_positive_cost": COST_FALSE_POSITIVE,

        "false_negative_cost": COST_FALSE_NEGATIVE,

        "cost_units": (
            "Illustrative relative units, not actual company financial data."
        ),

        "evaluation_population": (
            "Nested cross-validation training OOF predictions"
        ),

        "test_set_used": False,

        "targeting_interpretation": (
            "Predictive customer prioritization. "
            "Retention treatment effects were not evaluated."
        )

    }

    with open(
        output_dir / "capacity_targeting_metadata_v2.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\n6. SAVED ARTIFACTS")

    print(
        "reports/optimization_v2/capacity_targeting_results_v2.csv"
    )

    print(
        "reports/optimization_v2/top20_customer_target_list_v2.csv"
    )

    print(
        "reports/optimization_v2/capacity_targeting_metadata_v2.json"
    )

    print(
        "reports/figures/21_capacity_targeting_gains_v2.png"
    )

    print(
        "reports/figures/22_capacity_recall_comparison_v2.png"
    )

    print("\n" + "=" * 75)

    print("BUSINESS CAPACITY TARGETING COMPLETED")

    print("=" * 75)

    print(
        "All comparisons used training out-of-fold predictions."
    )

    print(
        "Reserved test data remains untouched."
    )


if __name__ == "__main__":
    main()

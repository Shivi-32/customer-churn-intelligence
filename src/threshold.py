import json
import math

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
    log_loss
)

from sklearn.calibration import calibration_curve

from src.config import ROOT


# -------------------------------------------------
# BUSINESS COST ASSUMPTIONS
# -------------------------------------------------

COST_FALSE_POSITIVE = 1.0
COST_FALSE_NEGATIVE = 5.0

THRESHOLD_COUNT = 999

sns.set_theme(style="whitegrid")


def calculate_cost(y_true, y_pred):

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    cost = (
        fp * COST_FALSE_POSITIVE
        +
        fn * COST_FALSE_NEGATIVE
    )

    return cost, tn, fp, fn, tp


def calculate_metrics(y_true, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    cost, tn, fp, fn, tp = calculate_cost(
        y_true,
        predictions
    )

    return {

        "threshold": float(threshold),

        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),

        "precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "f1": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),

        "total_cost": float(cost)
    }


def main():

    print("=" * 70)
    print("CUSTOMER CHURN - THRESHOLD OPTIMIZATION")
    print("=" * 70)

    reports_dir = ROOT / "reports"
    figures_dir = reports_dir / "figures"
    models_dir = ROOT / "models"

    figures_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------
    # 1. LOAD OUT-OF-FOLD PREDICTIONS
    # -------------------------------------------------

    oof_path = reports_dir / "oof_predictions.csv"

    if not oof_path.exists():
        raise FileNotFoundError(
            "OOF predictions not found. Run src.train first."
        )

    df = pd.read_csv(oof_path)

    y_true = df["y_true"].to_numpy(dtype=int)

    probabilities = df[
        "oof_probability"
    ].to_numpy(dtype=float)

    if not np.isfinite(probabilities).all():
        raise ValueError("Invalid probability values found.")

    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Probabilities must be between 0 and 1.")

    print("\n1. OUT-OF-FOLD DATA")

    print("Observations:", len(y_true))
    print("Actual churners:", int(y_true.sum()))
    print("OOF PR-AUC:", round(
        average_precision_score(y_true, probabilities), 4
    ))
    print("OOF ROC-AUC:", round(
        roc_auc_score(y_true, probabilities), 4
    ))

    # -------------------------------------------------
    # 2. OPTIMIZE COST-BASED THRESHOLD
    # -------------------------------------------------

    print("\n2. BUSINESS COST ASSUMPTIONS")

    print("False positive cost:", COST_FALSE_POSITIVE)
    print("False negative cost:", COST_FALSE_NEGATIVE)

    thresholds = np.linspace(
        0.001,
        0.999,
        THRESHOLD_COUNT
    )

    costs = []

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        cost, _, _, _, _ = calculate_cost(
            y_true,
            predictions
        )

        costs.append(cost)

    costs = np.array(costs)

    minimum_cost = costs.min()

    best_indices = np.flatnonzero(
        costs == minimum_cost
    )

    # Prefer the highest threshold when costs tie.
    best_index = best_indices[-1]

    best_threshold = float(
        thresholds[best_index]
    )

    print("\n3. OPTIMAL THRESHOLD")

    print("Selected threshold:", round(best_threshold, 4))
    print("Minimum OOF business cost:", minimum_cost)

    # -------------------------------------------------
    # 3. COMPARE DEFAULT AND OPTIMIZED THRESHOLD
    # -------------------------------------------------

    default_metrics = calculate_metrics(
        y_true,
        probabilities,
        0.5
    )

    optimized_metrics = calculate_metrics(
        y_true,
        probabilities,
        best_threshold
    )

    comparison = pd.DataFrame([
        {"Strategy": "Default 0.50", **default_metrics},
        {"Strategy": "Cost Optimized", **optimized_metrics}
    ])

    print("\n4. THRESHOLD COMPARISON")

    print(
        comparison.round(4).to_string(index=False)
    )

    # -------------------------------------------------
    # 4. CALIBRATION ANALYSIS
    # -------------------------------------------------

    print("\n5. PROBABILITY CALIBRATION")

    brier = brier_score_loss(
        y_true,
        probabilities
    )

    cross_entropy = log_loss(
        y_true,
        probabilities,
        labels=[0, 1]
    )

    print("Brier Score:", round(brier, 5))
    print("Log Loss:", round(cross_entropy, 5))

    fraction_positive, mean_predicted = calibration_curve(
        y_true,
        probabilities,
        n_bins=10,
        strategy="quantile"
    )

    plt.figure(figsize=(8, 6))

    plt.plot(
        mean_predicted,
        fraction_positive,
        marker="o",
        label="Model calibration"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect calibration"
    )

    plt.xlabel("Mean Predicted Probability")
    plt.ylabel("Fraction of Actual Churners")

    plt.title("Out-of-Fold Probability Calibration")

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        figures_dir / "09_oof_calibration.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # -------------------------------------------------
    # 5. COST CURVE
    # -------------------------------------------------

    plt.figure(figsize=(9, 6))

    plt.plot(
        thresholds,
        costs,
        label="OOF business cost"
    )

    plt.axvline(
        best_threshold,
        linestyle="--",
        label=f"Selected threshold: {best_threshold:.3f}"
    )

    plt.xlabel("Classification Threshold")
    plt.ylabel("Total Relative Business Cost")

    plt.title("Cost-Based Threshold Optimization")

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        figures_dir / "10_oof_cost_curve.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # -------------------------------------------------
    # 6. LIFT AND GAIN ANALYSIS
    # -------------------------------------------------

    print("\n6. LIFT AND GAIN ANALYSIS")

    ranked = pd.DataFrame({

        "actual": y_true,
        "probability": probabilities

    }).sort_values(
        "probability",
        ascending=False
    ).reset_index(drop=True)

    total_customers = len(ranked)
    total_churners = int(ranked["actual"].sum())

    if total_churners == 0:
        raise ValueError("No positive cases found.")

    ranked["rank"] = np.arange(1, total_customers + 1)

    ranked["decile"] = np.minimum(
        (np.arange(total_customers) * 10)
        // total_customers,
        9
    )

    decile_table = (
        ranked.groupby("decile")
        .agg(
            customers=("actual", "count"),
            churners=("actual", "sum"),
            average_probability=("probability", "mean")
        )
        .reset_index()
    )

    decile_table["churn_rate"] = (
        decile_table["churners"]
        / decile_table["customers"]
    )

    overall_churn_rate = (
        total_churners / total_customers
    )

    decile_table["lift"] = (
        decile_table["churn_rate"]
        / overall_churn_rate
    )

    print("\nDecile performance:")
    print(
        decile_table.round(4).to_string(index=False)
    )

    top_20_count = math.ceil(
        total_customers * 0.20
    )

    top_20_churners = int(
        ranked.head(top_20_count)["actual"].sum()
    )

    top_20_capture = (
        top_20_churners / total_churners
    )

    print("\nTOP 20% CUSTOMER ANALYSIS")

    print("Customers selected:", top_20_count)
    print("Actual churners captured:", top_20_churners)

    print(
        "Percentage of all churners captured:",
        round(top_20_capture * 100, 2),
        "%"
    )

    ranked["cumulative_customers"] = (
        ranked["rank"] / total_customers
    )

    ranked["cumulative_churners"] = (
        ranked["actual"].cumsum() / total_churners
    )

    plt.figure(figsize=(9, 6))

    plt.plot(
        ranked["cumulative_customers"],
        ranked["cumulative_churners"],
        label="Model cumulative gain"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random selection"
    )

    plt.xlabel("Cumulative Proportion of Customers Contacted")
    plt.ylabel("Cumulative Proportion of Churners Identified")

    plt.title("Customer Churn Cumulative Gains Chart")

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        figures_dir / "11_oof_lift_gain.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # -------------------------------------------------
    # 7. SAVE THRESHOLD CONFIGURATION
    # -------------------------------------------------

    threshold_config = {

        "threshold": best_threshold,

        "cost_false_positive": COST_FALSE_POSITIVE,

        "cost_false_negative": COST_FALSE_NEGATIVE,

        "cost_assumptions": (
            "Illustrative relative cost units. "
            "Not actual company financial data."
        ),

        "selection_method": (
            "Minimum empirical cost on training "
            "out-of-fold predictions."
        ),

        "selection_data": "Training data OOF predictions",

        "minimum_oof_cost": float(minimum_cost),

        "oof_top_20_percent_churn_capture": float(
            top_20_capture
        ),

        "oof_brier_score": float(brier),

        "oof_log_loss": float(cross_entropy),

        "probability_calibration": "Evaluated, not recalibrated"
    }

    with open(
        models_dir / "threshold_config.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            threshold_config,
            file,
            indent=4
        )

    comparison.to_csv(
        reports_dir / "oof_threshold_comparison.csv",
        index=False
    )

    decile_table.to_csv(
        reports_dir / "oof_decile_analysis.csv",
        index=False
    )

    print("\n7. SAVED ARTIFACTS")

    print("models/threshold_config.json")
    print("reports/oof_threshold_comparison.csv")
    print("reports/oof_decile_analysis.csv")

    print("reports/figures/09_oof_calibration.png")
    print("reports/figures/10_oof_cost_curve.png")
    print("reports/figures/11_oof_lift_gain.png")

    print("\n" + "=" * 70)
    print("THRESHOLD OPTIMIZATION COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()

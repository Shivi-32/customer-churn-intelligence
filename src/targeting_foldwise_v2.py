import math
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold

from src.config import ROOT, TARGET, ID_COL, RANDOM_STATE
from src.data import load_raw, clean


CAPACITY_LEVELS = [0.10, 0.20, 0.30]

METHODS = [
    "uncalibrated",
    "sigmoid",
    "isotonic"
]

FP_COST = 1.0
FN_COST = 5.0


def evaluate_top_k(y_true, probabilities, capacity):

    y_true = np.asarray(y_true)

    probabilities = np.asarray(probabilities)

    total = len(y_true)

    total_churners = int(y_true.sum())

    k = math.ceil(total * capacity)

    ranked_indices = np.argsort(
        -probabilities,
        kind="stable"
    )

    selected_indices = ranked_indices[:k]

    actual_selected = y_true[selected_indices]

    tp = int(actual_selected.sum())

    fp = k - tp

    fn = total_churners - tp

    precision = tp / k

    recall = tp / total_churners

    overall_churn = total_churners / total

    lift = precision / overall_churn

    cost = (
        fp * FP_COST
        +
        fn * FN_COST
    )

    return {

        "customers_contacted": k,

        "churners_captured": tp,

        "false_positives": fp,

        "missed_churners": fn,

        "precision_at_k": precision,

        "recall_at_k": recall,

        "lift_at_k": lift,

        "relative_business_cost": cost

    }


def main():

    print("=" * 75)
    print("V2 - FOLD-WISE BUSINESS TARGETING VALIDATION")
    print("=" * 75)

    output_dir = ROOT / "reports" / "optimization_v2"

    predictions_path = (
        output_dir / "calibration_oof_predictions_v2.csv"
    )

    predictions = pd.read_csv(predictions_path)

    df = clean(load_raw())

    X = df.drop(
        columns=[TARGET, ID_COL],
        errors="ignore"
    )

    y = df[TARGET].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE
    )

    if len(predictions) != len(X_train):

        raise ValueError("OOF prediction count mismatch.")

    if not np.array_equal(
        predictions["y_true"].to_numpy(),
        y_train.to_numpy()
    ):

        raise ValueError("OOF target alignment mismatch.")

    # Reconstruct the exact outer-fold assignments.

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    fold_ids = np.full(
        len(X_train),
        -1
    )

    for fold, (_, valid_idx) in enumerate(
        cv.split(X_train, y_train),
        start=1
    ):

        fold_ids[valid_idx] = fold

    if (fold_ids == -1).any():

        raise ValueError("Some observations have no fold assignment.")

    predictions["fold"] = fold_ids

    records = []

    print("\nCalculating targeting metrics within each fold...")

    for fold in range(1, 6):

        fold_data = predictions[
            predictions["fold"] == fold
        ]

        y_fold = fold_data["y_true"].to_numpy()

        print(f"\nOuter fold {fold}")

        for method in METHODS:

            probabilities = fold_data[method].to_numpy()

            for capacity in CAPACITY_LEVELS:

                result = evaluate_top_k(
                    y_fold,
                    probabilities,
                    capacity
                )

                records.append({

                    "fold": fold,

                    "method": method,

                    "capacity": capacity,

                    **result

                })

    results = pd.DataFrame(records)

    # Aggregate fold-level results.

    summary = (
        results.groupby(
            ["method", "capacity"]
        )
        .agg(
            precision_mean=("precision_at_k", "mean"),
            precision_std=("precision_at_k", "std"),

            recall_mean=("recall_at_k", "mean"),
            recall_std=("recall_at_k", "std"),

            lift_mean=("lift_at_k", "mean"),
            lift_std=("lift_at_k", "std"),

            contacted_mean=("customers_contacted", "mean"),

            churners_captured_mean=("churners_captured", "mean"),

            business_cost_mean=("relative_business_cost", "mean"),

            business_cost_std=("relative_business_cost", "std")
        )
        .reset_index()
    )

    print("\n" + "=" * 75)
    print("FOLD-WISE TARGETING SUMMARY")
    print("=" * 75)

    print(
        summary.round(4).to_string(index=False)
    )

    print("\nDETAILED FOLD RESULTS")

    print(
        results.round(4).to_string(index=False)
    )

    # Save results.

    results.to_csv(
        output_dir / "targeting_fold_results_v2.csv",
        index=False
    )

    summary.to_csv(
        output_dir / "targeting_fold_summary_v2.csv",
        index=False
    )

    print("\nSaved:")

    print("targeting_fold_results_v2.csv")

    print("targeting_fold_summary_v2.csv")

    print("\n" + "=" * 75)
    print("FOLD-WISE TARGETING VALIDATION COMPLETED")
    print("=" * 75)

    print(
        "Customer ranking was performed independently "
        "within each outer validation fold."
    )

    print(
        "The reserved test partition was not used."
    )


if __name__ == "__main__":
    main()

import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_curve,
    precision_recall_curve
)

from sklearn.calibration import calibration_curve

from src.config import (
    ROOT,
    TARGET,
    ID_COL,
    RANDOM_STATE,
    MODELS_DIR
)

from src.data import load_raw, clean


FP_COST = 1.0
FN_COST = 5.0

BOOTSTRAP_ITERATIONS = 1000


def calculate_metrics(
    y_true,
    probabilities,
    threshold
):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {

        "Threshold": float(threshold),

        "Accuracy": float(
            accuracy_score(y_true, predictions)
        ),

        "Precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "Recall": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "F1": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "ROC_AUC": float(
            roc_auc_score(
                y_true,
                probabilities
            )
        ),

        "PR_AUC": float(
            average_precision_score(
                y_true,
                probabilities
            )
        ),

        "Brier_Score": float(
            brier_score_loss(
                y_true,
                probabilities
            )
        ),

        "Log_Loss": float(
            log_loss(
                y_true,
                probabilities,
                labels=[0, 1]
            )
        ),

        "Specificity": float(
            tn / (tn + fp)
        ),

        "TN": int(tn),

        "FP": int(fp),

        "FN": int(fn),

        "TP": int(tp),

        "Business_Cost": float(
            fp * FP_COST + fn * FN_COST
        )

    }


def paired_bootstrap(
    y_true,
    probabilities_v1,
    probabilities_v2,
    iterations=1000
):

    rng = np.random.default_rng(RANDOM_STATE)

    y_true = np.asarray(y_true)

    positive_indices = np.flatnonzero(
        y_true == 1
    )

    negative_indices = np.flatnonzero(
        y_true == 0
    )

    differences_pr = []
    differences_roc = []

    for _ in range(iterations):

        sampled_positive = rng.choice(
            positive_indices,
            size=len(positive_indices),
            replace=True
        )

        sampled_negative = rng.choice(
            negative_indices,
            size=len(negative_indices),
            replace=True
        )

        sampled_indices = np.concatenate([
            sampled_positive,
            sampled_negative
        ])

        y_sample = y_true[sampled_indices]

        p1 = probabilities_v1[sampled_indices]

        p2 = probabilities_v2[sampled_indices]

        pr1 = average_precision_score(
            y_sample,
            p1
        )

        pr2 = average_precision_score(
            y_sample,
            p2
        )

        roc1 = roc_auc_score(
            y_sample,
            p1
        )

        roc2 = roc_auc_score(
            y_sample,
            p2
        )

        differences_pr.append(pr2 - pr1)

        differences_roc.append(roc2 - roc1)

    return {

        "PR_AUC_difference_V2_minus_V1": float(
            average_precision_score(
                y_true,
                probabilities_v2
            )
            -
            average_precision_score(
                y_true,
                probabilities_v1
            )
        ),

        "PR_AUC_difference_CI_95": [
            float(np.percentile(differences_pr, 2.5)),
            float(np.percentile(differences_pr, 97.5))
        ],

        "ROC_AUC_difference_V2_minus_V1": float(
            roc_auc_score(
                y_true,
                probabilities_v2
            )
            -
            roc_auc_score(
                y_true,
                probabilities_v1
            )
        ),

        "ROC_AUC_difference_CI_95": [
            float(np.percentile(differences_roc, 2.5)),
            float(np.percentile(differences_roc, 97.5))
        ],

        "bootstrap_iterations": iterations,

        "method": "Paired stratified bootstrap"

    }


def main():

    print("=" * 75)

    print("FINAL BASELINE V1 VS OPTIMIZED V2 EVALUATION")

    print("=" * 75)

    # -------------------------------------------------
    # 1. LOAD DATA
    # -------------------------------------------------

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

    print("\n1. TEST DATA")

    print("Test observations:", len(X_test))

    print("Actual churners:", int(y_test.sum()))

    print(
        "Actual churn rate:",
        round(y_test.mean() * 100, 2),
        "%"
    )

    # -------------------------------------------------
    # 2. LOAD V1 AND V2 ARTIFACTS
    # -------------------------------------------------

    v1_dir = MODELS_DIR / "baseline_v1"

    v2_dir = MODELS_DIR / "optimized_v2"

    required_files = [

        v1_dir / "best_model.joblib",

        v1_dir / "threshold_config.json",

        v2_dir / "calibrated_model.joblib",

        v2_dir / "threshold_config.json"

    ]

    for path in required_files:

        if not path.exists():

            raise FileNotFoundError(
                f"Required model artifact missing: {path}"
            )

    model_v1 = joblib.load(
        v1_dir / "best_model.joblib"
    )

    model_v2 = joblib.load(
        v2_dir / "calibrated_model.joblib"
    )

    with open(
        v1_dir / "threshold_config.json",
        encoding="utf-8"
    ) as file:

        config_v1 = json.load(file)

    with open(
        v2_dir / "threshold_config.json",
        encoding="utf-8"
    ) as file:

        config_v2 = json.load(file)

    threshold_v1 = float(
        config_v1["threshold"]
    )

    threshold_v2 = float(
        config_v2["threshold"]
    )

    print("\n2. MODEL CONFIGURATION")

    print("V1 threshold:", threshold_v1)

    print("V2 threshold:", threshold_v2)

    print("V1 cost assumptions:", FP_COST, FN_COST)

    print("V2 cost assumptions:", FP_COST, FN_COST)

    # -------------------------------------------------
    # 3. GENERATE TEST PROBABILITIES
    # -------------------------------------------------

    print("\n3. GENERATING TEST PREDICTIONS")

    probabilities_v1 = model_v1.predict_proba(
        X_test
    )[:, 1]

    probabilities_v2 = model_v2.predict_proba(
        X_test
    )[:, 1]

    for name, probabilities in [
        ("V1", probabilities_v1),
        ("V2", probabilities_v2)
    ]:

        if not np.isfinite(probabilities).all():

            raise ValueError(
                f"Invalid probabilities generated by {name}."
            )

        if (
            (probabilities < 0)
            |
            (probabilities > 1)
        ).any():

            raise ValueError(
                f"Probability outside [0,1] for {name}."
            )

    print("Both models generated valid probabilities.")

    # -------------------------------------------------
    # 4. EVALUATE V1
    # -------------------------------------------------

    print("\n4. EVALUATING BASELINE V1")

    metrics_v1 = calculate_metrics(
        y_test,
        probabilities_v1,
        threshold_v1
    )

    # -------------------------------------------------
    # 5. EVALUATE V2
    # -------------------------------------------------

    print("\n5. EVALUATING CALIBRATED V2")

    metrics_v2 = calculate_metrics(
        y_test,
        probabilities_v2,
        threshold_v2
    )

    # -------------------------------------------------
    # 6. COMPARISON
    # -------------------------------------------------

    comparison = pd.DataFrame({

        "Metric": list(metrics_v1.keys()),

        "Baseline_V1": list(metrics_v1.values()),

        "Optimized_V2": list(metrics_v2.values())

    })

    comparison["Difference_V2_minus_V1"] = (
        comparison["Optimized_V2"]
        -
        comparison["Baseline_V1"]
    )

    print("\n6. FINAL TEST COMPARISON")

    print(
        comparison.round(5).to_string(index=False)
    )

    # -------------------------------------------------
    # 7. BOOTSTRAP COMPARISON
    # -------------------------------------------------

    print("\n7. PAIRED BOOTSTRAP ANALYSIS")

    bootstrap_results = paired_bootstrap(
        y_test,
        probabilities_v1,
        probabilities_v2,
        BOOTSTRAP_ITERATIONS
    )

    for key, value in bootstrap_results.items():

        print(f"{key}: {value}")

    # -------------------------------------------------
    # 8. SAVE TEST PREDICTIONS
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

    prediction_df = pd.DataFrame({

        "customerID": df.loc[X_test.index, ID_COL].to_numpy(),

        "actual_churn": y_test.to_numpy(),

        "v1_probability": probabilities_v1,

        "v2_probability": probabilities_v2,

        "v1_prediction": (
            probabilities_v1 >= threshold_v1
        ).astype(int),

        "v2_prediction": (
            probabilities_v2 >= threshold_v2
        ).astype(int)

    })

    prediction_df.to_csv(
        output_dir / "test_predictions_v1_v2.csv",
        index=False
    )

    comparison.to_csv(
        output_dir / "final_test_comparison_v1_v2.csv",
        index=False
    )

    # -------------------------------------------------
    # 9. CONFUSION MATRIX FIGURES
    # -------------------------------------------------

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12, 5)
    )

    from sklearn.metrics import ConfusionMatrixDisplay

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        prediction_df["v1_prediction"],
        display_labels=["No Churn", "Churn"],
        ax=axes[0],
        colorbar=False
    )

    axes[0].set_title("Baseline V1")

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        prediction_df["v2_prediction"],
        display_labels=["No Churn", "Churn"],
        ax=axes[1],
        colorbar=False
    )

    axes[1].set_title("Optimized V2")

    plt.tight_layout()

    plt.savefig(
        figures_dir / "23_v1_v2_confusion_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # -------------------------------------------------
    # 10. ROC CURVES
    # -------------------------------------------------

    fpr_v1, tpr_v1, _ = roc_curve(
        y_test,
        probabilities_v1
    )

    fpr_v2, tpr_v2, _ = roc_curve(
        y_test,
        probabilities_v2
    )

    plt.figure(figsize=(8, 6))

    plt.plot(
        fpr_v1,
        tpr_v1,
        label=f"V1 ROC-AUC = {metrics_v1['ROC_AUC']:.4f}"
    )

    plt.plot(
        fpr_v2,
        tpr_v2,
        label=f"V2 ROC-AUC = {metrics_v2['ROC_AUC']:.4f}"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    plt.xlabel("False Positive Rate")

    plt.ylabel("True Positive Rate")

    plt.title("Baseline V1 vs Optimized V2 - ROC")

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        figures_dir / "24_v1_v2_roc_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # -------------------------------------------------
    # 11. PRECISION-RECALL CURVES
    # -------------------------------------------------

    precision_v1, recall_v1, _ = precision_recall_curve(
        y_test,
        probabilities_v1
    )

    precision_v2, recall_v2, _ = precision_recall_curve(
        y_test,
        probabilities_v2
    )

    plt.figure(figsize=(8, 6))

    plt.plot(
        recall_v1,
        precision_v1,
        label=f"V1 AP = {metrics_v1['PR_AUC']:.4f}"
    )

    plt.plot(
        recall_v2,
        precision_v2,
        label=f"V2 AP = {metrics_v2['PR_AUC']:.4f}"
    )

    plt.xlabel("Recall")

    plt.ylabel("Precision")

    plt.title("Baseline V1 vs Optimized V2 - PR Curve")

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        figures_dir / "25_v1_v2_pr_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # -------------------------------------------------
    # 12. CALIBRATION COMPARISON
    # -------------------------------------------------

    plt.figure(figsize=(8, 6))

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect Calibration"
    )

    for name, probabilities in [
        ("V1", probabilities_v1),
        ("V2", probabilities_v2)
    ]:

        observed, predicted = calibration_curve(
            y_test,
            probabilities,
            n_bins=10,
            strategy="quantile"
        )

        plt.plot(
            predicted,
            observed,
            marker="o",
            label=name
        )

    plt.xlabel("Mean Predicted Probability")

    plt.ylabel("Observed Churn Frequency")

    plt.title("V1 vs V2 Test Calibration")

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        figures_dir / "26_v1_v2_calibration.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # -------------------------------------------------
    # 13. SAVE FINAL JSON REPORT
    # -------------------------------------------------

    final_report = {

        "comparison": "Baseline V1 vs Calibrated V2",

        "test_observations": len(X_test),

        "test_churn_rate": float(y_test.mean()),

        "false_positive_cost": FP_COST,

        "false_negative_cost": FN_COST,

        "v1": metrics_v1,

        "v2": metrics_v2,

        "bootstrap": bootstrap_results,

        "test_set_used_during_v2_training": False,

        "test_set_used_for_v2_threshold_selection": False,

        "comparison_notes": [
            "Both models evaluated on identical test observations.",
            "V1 had been evaluated previously during development.",
            "V2 reserved test evaluation was performed after model and threshold freezing.",
            "Business cost values are illustrative relative units."
        ]

    }

    with open(
        output_dir / "final_test_report_v1_v2.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            final_report,
            file,
            indent=4
        )

    # -------------------------------------------------
    # 14. FINAL SUMMARY
    # -------------------------------------------------

    print("\n8. SAVED ARTIFACTS")

    print("final_test_comparison_v1_v2.csv")

    print("test_predictions_v1_v2.csv")

    print("final_test_report_v1_v2.json")

    print("\nGenerated figures:")

    print("23_v1_v2_confusion_matrix.png")

    print("24_v1_v2_roc_comparison.png")

    print("25_v1_v2_pr_comparison.png")

    print("26_v1_v2_calibration.png")

    print("\n" + "=" * 75)

    print("FINAL V1 VS V2 EVALUATION COMPLETED")

    print("=" * 75)

    print("Both models used the same held-out test observations.")

    print("No model or threshold was changed using test results.")


if __name__ == "__main__":
    main()

import json

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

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
    TARGET,
    ID_COL,
    RANDOM_STATE,
    MODELS_DIR,
    ROOT
)

from src.data import load_raw, clean


sns.set_theme(style="whitegrid")


def evaluate_predictions(y_true, probabilities, threshold, fp_cost, fn_cost):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    total_cost = (
        fp * fp_cost +
        fn * fn_cost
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

        "f1_score": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "roc_auc": float(
            roc_auc_score(y_true, probabilities)
        ),

        "pr_auc": float(
            average_precision_score(y_true, probabilities)
        ),

        "brier_score": float(
            brier_score_loss(y_true, probabilities)
        ),

        "log_loss": float(
            log_loss(y_true, probabilities, labels=[0, 1])
        ),

        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),

        "specificity": float(
            tn / (tn + fp)
        ),

        "total_business_cost": float(total_cost)
    }


def plot_confusion_matrix(y_true, predictions, figures_dir):

    cm = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    )

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Churn", "Churn"],
        yticklabels=["No Churn", "Churn"]
    )

    plt.title("Test Set Confusion Matrix")
    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")

    plt.tight_layout()

    plt.savefig(
        figures_dir / "12_test_confusion_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def plot_roc_curve(y_true, probabilities, figures_dir):

    fpr, tpr, _ = roc_curve(
        y_true,
        probabilities
    )

    auc = roc_auc_score(
        y_true,
        probabilities
    )

    plt.figure(figsize=(8, 6))

    plt.plot(
        fpr,
        tpr,
        label=f"XGBoost ROC-AUC = {auc:.4f}"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")

    plt.title("Test Set ROC Curve")

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        figures_dir / "13_test_roc_curve.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def plot_pr_curve(y_true, probabilities, figures_dir):

    precision, recall, _ = precision_recall_curve(
        y_true,
        probabilities
    )

    ap = average_precision_score(
        y_true,
        probabilities
    )

    plt.figure(figsize=(8, 6))

    plt.plot(
        recall,
        precision,
        label=f"Average Precision = {ap:.4f}"
    )

    baseline = np.mean(y_true)

    plt.axhline(
        baseline,
        linestyle="--",
        label=f"Churn prevalence = {baseline:.4f}"
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")

    plt.title("Test Set Precision-Recall Curve")

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        figures_dir / "14_test_pr_curve.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def plot_calibration(y_true, probabilities, figures_dir):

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
        label="XGBoost"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect Calibration"
    )

    plt.xlabel("Mean Predicted Probability")
    plt.ylabel("Fraction of Actual Churners")

    plt.title("Test Set Probability Calibration")

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        figures_dir / "15_test_calibration.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def subgroup_analysis(X_test, y_test, probabilities, predictions, reports_dir):

    print("\n6. SUBGROUP PERFORMANCE ANALYSIS")

    group_columns = [
        "Contract",
        "InternetService",
        "gender",
        "SeniorCitizen"
    ]

    analysis_df = X_test[group_columns].copy()

    analysis_df["actual"] = np.asarray(y_test)
    analysis_df["probability"] = probabilities
    analysis_df["predicted"] = predictions

    results = []

    for column in group_columns:

        grouped = analysis_df.groupby(
            column,
            dropna=False,
            observed=False
        )

        for group_name, group in grouped:

            actual = group["actual"]
            predicted = group["predicted"]

            tn, fp, fn, tp = confusion_matrix(
                actual,
                predicted,
                labels=[0, 1]
            ).ravel()

            specificity = (
                tn / (tn + fp)
                if (tn + fp) > 0
                else np.nan
            )

            results.append({

                "feature": column,

                "group": str(group_name),

                "support": len(group),

                "actual_churn_rate": actual.mean(),

                "predicted_churn_rate": predicted.mean(),

                "precision": precision_score(
                    actual,
                    predicted,
                    zero_division=0
                ),

                "recall": recall_score(
                    actual,
                    predicted,
                    zero_division=0
                ),

                "f1_score": f1_score(
                    actual,
                    predicted,
                    zero_division=0
                ),

                "specificity": specificity,

                "false_positive_rate": (
                    1 - specificity
                    if np.isfinite(specificity)
                    else np.nan
                )

            })

    subgroup_df = pd.DataFrame(results)

    print(
        subgroup_df.round(4).to_string(index=False)
    )

    subgroup_df.to_csv(
        reports_dir / "test_subgroup_analysis.csv",
        index=False
    )

    return subgroup_df


def main():

    print("=" * 70)
    print("CUSTOMER CHURN - FINAL TEST EVALUATION")
    print("=" * 70)

    reports_dir = ROOT / "reports"

    figures_dir = reports_dir / "figures"

    figures_dir.mkdir(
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
    # 2. RECREATE ORIGINAL TRAIN-TEST SPLIT
    # -------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE
    )

    print("\n1. TEST DATA INFORMATION")

    print("Test observations:", len(X_test))

    print("Actual churners:", int(y_test.sum()))

    print("Actual churn rate:", round(y_test.mean() * 100, 2), "%")

    # -------------------------------------------------
    # 3. LOAD SAVED MODEL
    # -------------------------------------------------

    model_path = MODELS_DIR / "best_model.joblib"

    threshold_path = MODELS_DIR / "threshold_config.json"

    metadata_path = MODELS_DIR / "metadata.json"

    with open(threshold_path, encoding="utf-8") as file:

        threshold_config = json.load(file)

    with open(metadata_path, encoding="utf-8") as file:

        metadata = json.load(file)

    pipeline = joblib.load(model_path)

    threshold = float(
        threshold_config["threshold"]
    )

    fp_cost = float(
        threshold_config["cost_false_positive"]
    )

    fn_cost = float(
        threshold_config["cost_false_negative"]
    )

    if not 0 <= threshold <= 1:
        raise ValueError("Invalid classification threshold.")

    print("\n2. FROZEN MODEL CONFIGURATION")

    print("Selected model:", metadata["selected_model"])

    print("Classification threshold:", threshold)

    print("False positive cost:", fp_cost)

    print("False negative cost:", fn_cost)

    # -------------------------------------------------
    # 4. PREDICT TEST PROBABILITIES
    # -------------------------------------------------

    probabilities = pipeline.predict_proba(
        X_test
    )[:, 1]

    if not np.isfinite(probabilities).all():
        raise ValueError("Invalid prediction probabilities.")

    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Predicted probabilities outside [0, 1].")

    # -------------------------------------------------
    # 5. EVALUATE BOTH THRESHOLDS
    # -------------------------------------------------

    print("\n3. FINAL TEST METRICS")

    default_metrics = evaluate_predictions(
        y_test,
        probabilities,
        0.5,
        fp_cost,
        fn_cost
    )

    optimized_metrics = evaluate_predictions(
        y_test,
        probabilities,
        threshold,
        fp_cost,
        fn_cost
    )

    comparison = pd.DataFrame([

        {
            "Strategy": "Default 0.50",
            **default_metrics
        },

        {
            "Strategy": "OOF Optimized",
            **optimized_metrics
        }

    ])

    print(
        comparison.round(4).to_string(index=False)
    )

    comparison.to_csv(
        reports_dir / "test_metrics_comparison.csv",
        index=False
    )

    # -------------------------------------------------
    # 6. SELECTED THRESHOLD PREDICTIONS
    # -------------------------------------------------

    predictions = (
        probabilities >= threshold
    ).astype(int)

    # -------------------------------------------------
    # 7. CONFUSION MATRIX
    # -------------------------------------------------

    print("\n4. CONFUSION MATRIX")

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    print(cm)

    plot_confusion_matrix(
        y_test,
        predictions,
        figures_dir
    )

    # -------------------------------------------------
    # 8. ROC CURVE
    # -------------------------------------------------

    print("\n5. GENERATING PERFORMANCE CURVES")

    plot_roc_curve(
        y_test,
        probabilities,
        figures_dir
    )

    # -------------------------------------------------
    # 9. PR CURVE
    # -------------------------------------------------

    plot_pr_curve(
        y_test,
        probabilities,
        figures_dir
    )

    # -------------------------------------------------
    # 10. CALIBRATION
    # -------------------------------------------------

    plot_calibration(
        y_test,
        probabilities,
        figures_dir
    )

    # -------------------------------------------------
    # 11. SUBGROUP ANALYSIS
    # -------------------------------------------------

    subgroup_analysis(
        X_test,
        y_test,
        probabilities,
        predictions,
        reports_dir
    )

    # -------------------------------------------------
    # 12. SAVE PREDICTIONS
    # -------------------------------------------------

    prediction_df = pd.DataFrame({

        "actual_churn": np.asarray(y_test),

        "churn_probability": probabilities,

        "predicted_churn": predictions,

        "classification_threshold": threshold

    })

    prediction_df.to_csv(
        reports_dir / "test_predictions.csv",
        index=False
    )

    # -------------------------------------------------
    # 13. SAVE FINAL METADATA
    # -------------------------------------------------

    final_metadata = {

        "selected_model": metadata["selected_model"],

        "classification_threshold": threshold,

        "evaluation_dataset": "Untouched stratified test set",

        "test_observations": len(X_test),

        "test_churn_rate": float(y_test.mean()),

        "false_positive_cost": fp_cost,

        "false_negative_cost": fn_cost,

        "optimized_threshold_test_metrics": optimized_metrics,

        "default_threshold_test_metrics": default_metrics,

        "threshold_was_selected_using": (
            "Training out-of-fold predictions"
        )

    }

    with open(
        reports_dir / "final_test_results.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            final_metadata,
            file,
            indent=4
        )

    # -------------------------------------------------
    # 14. FINAL SUMMARY
    # -------------------------------------------------

    print("\n7. GENERATED ARTIFACTS")

    print("reports/test_metrics_comparison.csv")
    print("reports/test_predictions.csv")
    print("reports/test_subgroup_analysis.csv")
    print("reports/final_test_results.json")

    print("\nFigures:")

    print("12_test_confusion_matrix.png")
    print("13_test_roc_curve.png")
    print("14_test_pr_curve.png")
    print("15_test_calibration.png")

    print("\n" + "=" * 70)
    print("FINAL TEST EVALUATION COMPLETED")
    print("=" * 70)

    print(
        "Test data was not used to select the model or threshold."
    )

    print(
        "Do not adjust the model or threshold based on these results."
    )


if __name__ == "__main__":
    main()

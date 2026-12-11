import json
import time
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
    brier_score_loss
)

from src.config import (
    ROOT,
    TARGET,
    ID_COL,
    RANDOM_STATE,
    MODELS_DIR
)

from src.data import load_raw, clean
from src.segmentation import assign_segments

from app.dynamic_shap import (
    build_dynamic_explainer,
    explain_customer
)


MISSING_LEVELS = [0.05, 0.10, 0.20, 0.30]
NOISE_LEVELS = [0.05, 0.10, 0.20]
REPEATS = 5


def calculate_metrics(y_true, probabilities, threshold):

    predictions = (probabilities >= threshold).astype(int)

    return {
        "accuracy": accuracy_score(y_true, predictions),

        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),

        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),

        "f1": f1_score(
            y_true, predictions, zero_division=0
        ),

        "roc_auc": roc_auc_score(y_true, probabilities),

        "average_precision": average_precision_score(
            y_true, probabilities
        ),

        "brier_score": brier_score_loss(
            y_true, probabilities
        )
    }


def generate_segments(
    df,
    X_test,
    y_test,
    probabilities,
    threshold,
    output_dir
):

    print("\n1. GENERATING V2 CUSTOMER SEGMENTS")

    segments = assign_segments(
        X_test.copy(),
        probabilities,
        threshold
    )

    segments.insert(
        0,
        ID_COL,
        df.loc[X_test.index, ID_COL].to_numpy()
    )

    segments["ActualChurn"] = y_test.to_numpy()

    summary = (
        segments.groupby("CustomerSegment")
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
        summary["Customers"] / len(segments) * 100
    )

    summary["AverageChurnProbability"] *= 100
    summary["ActualChurnRate"] *= 100

    summary = summary.round(2)

    segments["ChurnProbability"] *= 100

    segments.to_csv(
        output_dir / "customer_segments_v2.csv",
        index=False
    )

    summary.to_csv(
        output_dir / "segment_summary_v2.csv",
        index=False
    )

    print(summary.to_string(index=False))

    print("V2 segmentation reports saved.")


def generate_subgroups(
    X_test,
    y_test,
    probabilities,
    threshold,
    output_dir
):

    print("\n2. GENERATING V2 SUBGROUP ANALYSIS")

    columns = [
        "Contract",
        "InternetService",
        "gender",
        "SeniorCitizen"
    ]

    data = X_test[columns].copy()

    data["actual"] = np.asarray(y_test)

    data["probability"] = probabilities

    data["predicted"] = (
        probabilities >= threshold
    ).astype(int)

    records = []

    for column in columns:

        for name, group in data.groupby(
            column,
            observed=False
        ):

            actual = group["actual"]

            predicted = group["predicted"]

            tn, fp, fn, tp = confusion_matrix(
                actual,
                predicted,
                labels=[0, 1]
            ).ravel()

            specificity = (
                tn / (tn + fp)
                if tn + fp > 0
                else np.nan
            )

            records.append({

                "feature": column,
                "group": str(name),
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

    result = pd.DataFrame(records)

    result.to_csv(
        output_dir / "test_subgroup_analysis_v2.csv",
        index=False
    )

    print(result.round(4).to_string(index=False))

    print("V2 subgroup analysis saved.")


def introduce_missingness(X, rate, rng):

    corrupted = X.copy().astype(object)

    mask = rng.random(corrupted.shape) < rate

    return corrupted.mask(mask, np.nan)


def introduce_noise(X, train_std, level, rng):

    corrupted = X.copy()

    columns = [
        "tenure",
        "MonthlyCharges",
        "TotalCharges"
    ]

    for col in columns:

        noise = rng.normal(
            0,
            train_std[col] * level,
            len(corrupted)
        )

        corrupted[col] = (
            corrupted[col].astype(float) + noise
        )

    corrupted["tenure"] = (
        corrupted["tenure"]
        .clip(0, 72)
        .round()
        .astype(int)
    )

    corrupted["MonthlyCharges"] = (
        corrupted["MonthlyCharges"]
        .clip(lower=0)
    )

    corrupted["TotalCharges"] = (
        corrupted["TotalCharges"]
        .clip(lower=0)
    )

    return corrupted


def generate_robustness(
    pipeline,
    X_train,
    X_test,
    y_test,
    threshold,
    output_dir
):

    print("\n3. GENERATING V2 ROBUSTNESS RESULTS")

    baseline = pipeline.predict_proba(X_test)[:, 1]

    results = []

    results.append({

        "experiment": "Baseline",
        "corruption_level": 0,

        **calculate_metrics(
            y_test,
            baseline,
            threshold
        )

    })

    train_std = X_train[
        ["tenure", "MonthlyCharges", "TotalCharges"]
    ].std()

    for level in MISSING_LEVELS:

        repeats = []

        for repeat in range(REPEATS):

            rng = np.random.default_rng(
                RANDOM_STATE + repeat + int(level * 1000)
            )

            corrupted = introduce_missingness(
                X_test,
                level,
                rng
            )

            probabilities = pipeline.predict_proba(
                corrupted
            )[:, 1]

            repeats.append(
                calculate_metrics(
                    y_test,
                    probabilities,
                    threshold
                )
            )

        mean_metrics = pd.DataFrame(repeats).mean()

        results.append({

            "experiment": "Missing Values",
            "corruption_level": level,

            **mean_metrics.to_dict()

        })

        print(
            f"Missing {level * 100:.0f}%: "
            f"PR-AUC = {mean_metrics['average_precision']:.4f}"
        )

    for level in NOISE_LEVELS:

        repeats = []

        for repeat in range(REPEATS):

            rng = np.random.default_rng(
                RANDOM_STATE + repeat + int(level * 1000) + 5000
            )

            corrupted = introduce_noise(
                X_test,
                train_std,
                level,
                rng
            )

            probabilities = pipeline.predict_proba(
                corrupted
            )[:, 1]

            repeats.append(
                calculate_metrics(
                    y_test,
                    probabilities,
                    threshold
                )
            )

        mean_metrics = pd.DataFrame(repeats).mean()

        results.append({

            "experiment": "Numerical Noise",
            "corruption_level": level,

            **mean_metrics.to_dict()

        })

        print(
            f"Noise {level} SD: "
            f"PR-AUC = {mean_metrics['average_precision']:.4f}"
        )

    result = pd.DataFrame(results)

    result.to_csv(
        output_dir / "robustness_results_v2.csv",
        index=False
    )

    print("V2 robustness report saved.")


def generate_global_shap(
    pipeline,
    X_test,
    output_dir,
    figures_dir
):

    print("\n4. GENERATING V2 GLOBAL SHAP IMPORTANCE")

    explainer, feature_columns = build_dynamic_explainer(
        pipeline,
        background_size=50
    )

    sample = X_test.sample(
        n=min(30, len(X_test)),
        random_state=RANDOM_STATE
    )

    shap_records = []

    reconstruction_errors = []

    start_time = time.perf_counter()

    for index in range(len(sample)):

        customer = sample.iloc[[index]]

        explanation = explain_customer(
            explainer,
            customer,
            feature_columns,
            permutations=2
        )

        values = np.asarray(
            explanation.values,
            dtype=float
        ).reshape(-1)

        base = float(
            np.asarray(
                explanation.base_values,
                dtype=float
            ).reshape(-1)[0]
        )

        probability = float(
            pipeline.predict_proba(customer)[0, 1]
        )

        reconstruction = base + values.sum()

        error = abs(
            probability - reconstruction
        )

        reconstruction_errors.append(error)

        shap_records.append(values)

        print(
            f"Explained customer {index + 1}/{len(sample)}"
        )

    elapsed = time.perf_counter() - start_time

    shap_matrix = np.vstack(shap_records)

    importance = pd.DataFrame({

        "Feature": feature_columns,

        "Mean_Absolute_SHAP": np.mean(
            np.abs(shap_matrix),
            axis=0
        )

    }).sort_values(
        "Mean_Absolute_SHAP",
        ascending=False
    ).reset_index(drop=True)

    importance.to_csv(
        output_dir / "shap_feature_importance_v2.csv",
        index=False
    )

    # Create a global importance visualization.

    chart_data = importance.head(15).sort_values(
        "Mean_Absolute_SHAP"
    )

    plt.figure(figsize=(10, 7))

    plt.barh(
        chart_data["Feature"],
        chart_data["Mean_Absolute_SHAP"]
    )

    plt.xlabel("Mean Absolute SHAP Contribution")

    plt.ylabel("Customer Feature")

    plt.title("V2 Global SHAP Feature Importance")

    plt.tight_layout()

    plt.savefig(
        figures_dir / "28_v2_shap_global_importance.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    shap_metadata = {

        "model": "Optimized V2",

        "calibration": "Sigmoid",

        "explained_observations": len(sample),

        "background_observations": 50,

        "permutations": 2,

        "feature_count": len(feature_columns),

        "maximum_reconstruction_error": float(
            max(reconstruction_errors)
        ),

        "mean_reconstruction_error": float(
            np.mean(reconstruction_errors)
        ),

        "explanation_time_seconds": float(elapsed),

        "explanations_verified": bool(
            max(reconstruction_errors) < 1e-6
        )

    }

    with open(
        output_dir / "shap_metadata_v2.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            shap_metadata,
            file,
            indent=4
        )

    print("\nTop V2 features:")

    print(importance.head(15).to_string(index=False))

    print("\nMaximum SHAP reconstruction error:")

    print(f"{max(reconstruction_errors):.10f}")

    print("SHAP calculation time:", round(elapsed, 2), "seconds")

    print("V2 global SHAP report saved.")


def main():

    print("=" * 75)

    print("BUILDING V2 DASHBOARD REPORTS")

    print("=" * 75)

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

    # Load data.

    df = clean(load_raw())

    X = df.drop(
        columns=[TARGET, ID_COL],
        errors="ignore"
    )

    y = df[TARGET].astype(int)

    # Recreate original split.

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE
    )

    # Load final calibrated V2.

    model_dir = MODELS_DIR / "optimized_v2"

    pipeline = joblib.load(
        model_dir / "calibrated_model.joblib"
    )

    with open(
        model_dir / "threshold_config.json",
        encoding="utf-8"
    ) as file:

        threshold_config = json.load(file)

    threshold = float(
        threshold_config["threshold"]
    )

    probabilities = pipeline.predict_proba(
        X_test
    )[:, 1]

    print("\nModel: Optimized V2")

    print("Calibration: Sigmoid")

    print("Threshold:", threshold)

    print("Test observations:", len(X_test))

    # Generate V2 reports.

    generate_segments(
        df,
        X_test,
        y_test,
        probabilities,
        threshold,
        output_dir
    )

    generate_subgroups(
        X_test,
        y_test,
        probabilities,
        threshold,
        output_dir
    )

    generate_robustness(
        pipeline,
        X_train,
        X_test,
        y_test,
        threshold,
        output_dir
    )

    generate_global_shap(
        pipeline,
        X_test,
        output_dir,
        figures_dir
    )

    print("\n" + "=" * 75)

    print("V2 DASHBOARD REPORTS GENERATED")

    print("=" * 75)

    print("segment_summary_v2.csv")

    print("customer_segments_v2.csv")

    print("test_subgroup_analysis_v2.csv")

    print("robustness_results_v2.csv")

    print("shap_feature_importance_v2.csv")

    print("shap_metadata_v2.json")

    print("figures/28_v2_shap_global_importance.png")


if __name__ == "__main__":
    main()

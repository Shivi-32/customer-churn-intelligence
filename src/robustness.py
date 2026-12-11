import json

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss
)

from src.config import (
    TARGET,
    ID_COL,
    RANDOM_STATE,
    MODELS_DIR,
    ROOT
)

from src.data import load_raw, clean


MISSING_LEVELS = [0.05, 0.10, 0.20, 0.30]

NOISE_LEVELS = [0.05, 0.10, 0.20]

REPEATS = 5


def calculate_metrics(y_true, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    return {

        "accuracy": accuracy_score(
            y_true,
            predictions
        ),

        "precision": precision_score(
            y_true,
            predictions,
            zero_division=0
        ),

        "recall": recall_score(
            y_true,
            predictions,
            zero_division=0
        ),

        "f1": f1_score(
            y_true,
            predictions,
            zero_division=0
        ),

        "roc_auc": roc_auc_score(
            y_true,
            probabilities
        ),

        "average_precision": average_precision_score(
            y_true,
            probabilities
        ),

        "brier_score": brier_score_loss(
            y_true,
            probabilities
        )
    }


def introduce_missingness(X, rate, rng):

    corrupted = X.copy()

    mask = rng.random(corrupted.shape) < rate

    corrupted = corrupted.astype(object)

    corrupted = corrupted.mask(mask, np.nan)

    return corrupted


def introduce_noise(X, train_std, noise_level, rng):

    corrupted = X.copy()

    numerical_columns = [
        "tenure",
        "MonthlyCharges",
        "TotalCharges"
    ]

    for column in numerical_columns:

        noise = rng.normal(
            loc=0,
            scale=train_std[column] * noise_level,
            size=len(corrupted)
        )

        corrupted[column] = (
            corrupted[column].astype(float)
            + noise
        )

    # Preserve valid customer tenure.
    corrupted["tenure"] = (
        corrupted["tenure"]
        .clip(lower=0, upper=72)
        .round()
        .astype(int)
    )

    # Charges cannot be negative.
    corrupted["TotalCharges"] = (
        corrupted["TotalCharges"]
        .clip(lower=0)
    )

    return corrupted


def main():

    print("=" * 70)
    print("CUSTOMER CHURN - MODEL ROBUSTNESS TESTING")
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

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE
    )

    # -------------------------------------------------
    # 2. LOAD FROZEN MODEL
    # -------------------------------------------------

    pipeline = joblib.load(
        MODELS_DIR / "best_model.joblib"
    )

    with open(
        MODELS_DIR / "threshold_config.json",
        encoding="utf-8"
    ) as file:

        threshold_config = json.load(file)

    threshold = threshold_config["threshold"]

    # -------------------------------------------------
    # 3. BASELINE
    # -------------------------------------------------

    print("\n1. BASELINE PERFORMANCE")

    baseline_probabilities = pipeline.predict_proba(
        X_test
    )[:, 1]

    baseline_metrics = calculate_metrics(
        y_test,
        baseline_probabilities,
        threshold
    )

    print(
        pd.Series(baseline_metrics).round(4).to_string()
    )

    results = []

    results.append({

        "experiment": "Baseline",

        "corruption_level": 0,

        **baseline_metrics

    })

    # -------------------------------------------------
    # 4. MISSING VALUE ROBUSTNESS
    # -------------------------------------------------

    print("\n2. MISSING VALUE ROBUSTNESS")

    for level in MISSING_LEVELS:

        repeat_results = []

        for repeat in range(REPEATS):

            rng = np.random.default_rng(
                RANDOM_STATE + repeat + int(level * 1000)
            )

            corrupted_X = introduce_missingness(
                X_test,
                level,
                rng
            )

            probabilities = pipeline.predict_proba(
                corrupted_X
            )[:, 1]

            metrics = calculate_metrics(
                y_test,
                probabilities,
                threshold
            )

            repeat_results.append(metrics)

        mean_metrics = pd.DataFrame(
            repeat_results
        ).mean()

        results.append({

            "experiment": "Missing Values",

            "corruption_level": level,

            **mean_metrics.to_dict()

        })

        print(
            f"\nMissing feature cells: {level * 100:.0f}%"
        )

        print(
            mean_metrics.round(4).to_string()
        )

    # -------------------------------------------------
    # 5. NUMERICAL NOISE ROBUSTNESS
    # -------------------------------------------------

    print("\n3. NUMERICAL NOISE ROBUSTNESS")

    train_std = X_train[
        ["tenure", "MonthlyCharges", "TotalCharges"]
    ].std()

    for level in NOISE_LEVELS:

        repeat_results = []

        for repeat in range(REPEATS):

            rng = np.random.default_rng(
                RANDOM_STATE + repeat + int(level * 1000) + 5000
            )

            corrupted_X = introduce_noise(
                X_test,
                train_std,
                level,
                rng
            )

            probabilities = pipeline.predict_proba(
                corrupted_X
            )[:, 1]

            metrics = calculate_metrics(
                y_test,
                probabilities,
                threshold
            )

            repeat_results.append(metrics)

        mean_metrics = pd.DataFrame(
            repeat_results
        ).mean()

        results.append({

            "experiment": "Numerical Noise",

            "corruption_level": level,

            **mean_metrics.to_dict()

        })

        print(
            f"\nNoise magnitude: {level} standard deviations"
        )

        print(
            mean_metrics.round(4).to_string()
        )

    # -------------------------------------------------
    # 6. SAVE RESULTS
    # -------------------------------------------------

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        reports_dir / "robustness_results.csv",
        index=False
    )

    # -------------------------------------------------
    # 7. ROBUSTNESS SUMMARY
    # -------------------------------------------------

    print("\n4. COMPLETE ROBUSTNESS SUMMARY")

    print(
        results_df.round(4).to_string(index=False)
    )

    print("\n5. SAVED ARTIFACTS")

    print("reports/robustness_results.csv")

    print("\n" + "=" * 70)
    print("ROBUSTNESS TESTING COMPLETED")
    print("=" * 70)

    print(
        "All experiments used the same frozen model "
        "and classification threshold."
    )


if __name__ == "__main__":
    main()

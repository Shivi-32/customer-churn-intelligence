import json
import inspect

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold

from sklearn.calibration import (
    CalibratedClassifierCV,
    calibration_curve
)

from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
    log_loss
)

from xgboost import XGBClassifier

from src.config import (
    TARGET,
    ID_COL,
    RANDOM_STATE,
    ROOT
)

from src.data import load_raw, clean

from src.preprocessing import (
    get_column_types,
    build_preprocessor
)


OUTER_FOLDS = 5
CALIBRATION_FOLDS = 3

METHODS = [
    "sigmoid",
    "isotonic"
]


def create_pipeline(
    parameters,
    numeric_features,
    categorical_features
):

    pipeline = Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor(
                    numeric_features,
                    categorical_features
                )
            ),

            (
                "classifier",
                XGBClassifier(
                    objective="binary:logistic",
                    eval_metric="logloss",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                    verbosity=0
                )
            )
        ]
    )

    pipeline.set_params(**parameters)

    return pipeline


def create_calibrator(estimator, method, cv):

    parameters = inspect.signature(
        CalibratedClassifierCV
    ).parameters

    kwargs = {

        "method": method,

        "cv": cv,

        "ensemble": True

    }

    if "estimator" in parameters:

        kwargs["estimator"] = estimator

    else:

        kwargs["base_estimator"] = estimator

    if "n_jobs" in parameters:

        kwargs["n_jobs"] = 1

    return CalibratedClassifierCV(**kwargs)


def evaluate_probabilities(y_true, probabilities):

    probabilities = np.clip(
        probabilities,
        1e-15,
        1 - 1e-15
    )

    return {

        "PR_AUC": average_precision_score(
            y_true,
            probabilities
        ),

        "ROC_AUC": roc_auc_score(
            y_true,
            probabilities
        ),

        "Brier_Score": brier_score_loss(
            y_true,
            probabilities
        ),

        "Log_Loss": log_loss(
            y_true,
            probabilities,
            labels=[0, 1]
        )

    }


def main():

    print("=" * 75)
    print("OPTIMIZED V2 - PROBABILITY CALIBRATION")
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

    numeric, categorical = get_column_types(X_train)

    print("\nTraining observations:", len(X_train))

    # -------------------------------------------------
    # 2. LOAD NESTED CV PARAMETERS
    # -------------------------------------------------

    output_dir = ROOT / "reports" / "optimization_v2"

    figures_dir = ROOT / "reports" / "figures"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    figures_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    parameter_path = (
        output_dir / "nested_cv_parameters.json"
    )

    with open(
        parameter_path,
        encoding="utf-8"
    ) as file:

        fold_parameters = json.load(file)

    parameter_lookup = {

        item["fold"]: item["parameters"]

        for item in fold_parameters

    }

    # -------------------------------------------------
    # 3. INITIALIZE STORAGE
    # -------------------------------------------------

    methods = [
        "uncalibrated",
        "sigmoid",
        "isotonic"
    ]

    oof_predictions = {

        method: np.full(
            len(X_train),
            np.nan
        )

        for method in methods

    }

    fold_results = []

    # -------------------------------------------------
    # 4. OUTER CROSS-VALIDATION
    # -------------------------------------------------

    outer_cv = StratifiedKFold(
        n_splits=OUTER_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    print("\nStarting cross-fitted calibration experiments...")

    for fold, (train_idx, valid_idx) in enumerate(
        outer_cv.split(X_train, y_train),
        start=1
    ):

        print("\n" + "-" * 65)

        print(f"CALIBRATION OUTER FOLD {fold}/{OUTER_FOLDS}")

        X_outer_train = X_train.iloc[train_idx]

        X_outer_valid = X_train.iloc[valid_idx]

        y_outer_train = y_train.iloc[train_idx]

        y_outer_valid = y_train.iloc[valid_idx]

        parameters = parameter_lookup[fold]

        # ---------------------------------------------
        # 5. UNCALIBRATED MODEL
        # ---------------------------------------------

        base_pipeline = create_pipeline(
            parameters,
            numeric,
            categorical
        )

        base_pipeline.fit(
            X_outer_train,
            y_outer_train
        )

        raw_probabilities = base_pipeline.predict_proba(
            X_outer_valid
        )[:, 1]

        oof_predictions["uncalibrated"][
            valid_idx
        ] = raw_probabilities

        raw_metrics = evaluate_probabilities(
            y_outer_valid,
            raw_probabilities
        )

        fold_results.append({

            "fold": fold,

            "method": "uncalibrated",

            **raw_metrics

        })

        print(
            "Uncalibrated PR-AUC:",
            round(raw_metrics["PR_AUC"], 5)
        )

        # ---------------------------------------------
        # 6. SIGMOID AND ISOTONIC CALIBRATION
        # ---------------------------------------------

        for method in METHODS:

            print(f"Evaluating {method} calibration...")

            calibration_cv = StratifiedKFold(
                n_splits=CALIBRATION_FOLDS,
                shuffle=True,
                random_state=RANDOM_STATE + fold
            )

            estimator = create_pipeline(
                parameters,
                numeric,
                categorical
            )

            calibrated_model = create_calibrator(
                estimator,
                method,
                calibration_cv
            )

            calibrated_model.fit(
                X_outer_train,
                y_outer_train
            )

            probabilities = calibrated_model.predict_proba(
                X_outer_valid
            )[:, 1]

            oof_predictions[method][
                valid_idx
            ] = probabilities

            metrics = evaluate_probabilities(
                y_outer_valid,
                probabilities
            )

            fold_results.append({

                "fold": fold,

                "method": method,

                **metrics

            })

            print(
                f"{method} PR-AUC:",
                round(metrics["PR_AUC"], 5)
            )

            print(
                f"{method} Brier Score:",
                round(metrics["Brier_Score"], 5)
            )

    # -------------------------------------------------
    # 7. VERIFY COMPLETE OOF PREDICTIONS
    # -------------------------------------------------

    print("\nChecking OOF predictions...")

    for method in methods:

        probabilities = oof_predictions[method]

        if np.isnan(probabilities).any():

            raise ValueError(
                f"Incomplete OOF predictions for {method}."
            )

    # -------------------------------------------------
    # 8. POOLED OOF COMPARISON
    # -------------------------------------------------

    y_array = y_train.to_numpy()

    comparison_rows = []

    for method in methods:

        metrics = evaluate_probabilities(
            y_array,
            oof_predictions[method]
        )

        comparison_rows.append({

            "Method": method,

            **metrics

        })

    comparison = pd.DataFrame(
        comparison_rows
    )

    print("\n" + "=" * 75)

    print("POOLED OUT-OF-FOLD CALIBRATION RESULTS")

    print("=" * 75)

    print(
        comparison.round(5).to_string(index=False)
    )

    # -------------------------------------------------
    # 9. FOLD-WISE PERFORMANCE
    # -------------------------------------------------

    folds_df = pd.DataFrame(fold_results)

    fold_summary = (
        folds_df.groupby("method")
        .agg({

            "PR_AUC": ["mean", "std"],

            "ROC_AUC": ["mean", "std"],

            "Brier_Score": ["mean", "std"],

            "Log_Loss": ["mean", "std"]

        })
    )

    print("\nFOLD-WISE PERFORMANCE SUMMARY")

    print(fold_summary.round(5).to_string())

    folds_df.to_csv(
        output_dir / "calibration_fold_results_v2.csv",
        index=False
    )

    comparison.to_csv(
        output_dir / "calibration_comparison_v2.csv",
        index=False
    )

    # -------------------------------------------------
    # 10. SAVE OOF PREDICTIONS
    # -------------------------------------------------

    oof_df = pd.DataFrame({

        "y_true": y_array,

        "uncalibrated": oof_predictions["uncalibrated"],

        "sigmoid": oof_predictions["sigmoid"],

        "isotonic": oof_predictions["isotonic"]

    })

    oof_df.to_csv(
        output_dir / "calibration_oof_predictions_v2.csv",
        index=False
    )

    # -------------------------------------------------
    # 11. CALIBRATION CURVE
    # -------------------------------------------------

    plt.figure(figsize=(9, 7))

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect calibration"
    )

    for method in methods:

        observed, predicted = calibration_curve(
            y_array,
            oof_predictions[method],
            n_bins=10,
            strategy="quantile"
        )

        plt.plot(
            predicted,
            observed,
            marker="o",
            label=method
        )

    plt.xlabel("Mean Predicted Probability")

    plt.ylabel("Observed Churn Frequency")

    plt.title("Nested OOF Probability Calibration Comparison")

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        figures_dir / "20_calibration_comparison_v2.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # -------------------------------------------------
    # 12. SELECT PROVISIONAL CALIBRATION METHOD
    # -------------------------------------------------

    # The selection considers pooled and fold-wise
    # Brier and log-loss performance.

    selection = fold_summary.copy()

    selection.columns = [
        "_".join(column)
        for column in selection.columns
    ]

    selection = selection.reset_index()

    selection = selection.sort_values(
        by=[
            "Brier_Score_mean",
            "Log_Loss_mean"
        ]
    )

    provisional_method = selection.iloc[0]["method"]

    summary = {

        "comparison_method": (
            "Nested outer validation with internal calibration CV"
        ),

        "outer_folds": OUTER_FOLDS,

        "calibration_folds": CALIBRATION_FOLDS,

        "methods": methods,

        "provisional_calibration_method": provisional_method,

        "selection_basis": (
            "Lowest mean outer-fold Brier Score, "
            "with Log Loss as secondary criterion."
        ),

        "test_set_used": False

    }

    with open(
        output_dir / "calibration_summary_v2.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\nPROVISIONAL CALIBRATION SELECTION")

    print("Method:", provisional_method)

    print(
        "Selection basis: Mean outer-fold Brier Score, "
        "followed by Log Loss."
    )

    print("\nSaved artifacts:")

    print("calibration_fold_results_v2.csv")

    print("calibration_comparison_v2.csv")

    print("calibration_oof_predictions_v2.csv")

    print("calibration_summary_v2.json")

    print("figures/20_calibration_comparison_v2.png")

    print("\n" + "=" * 75)

    print("PROBABILITY CALIBRATION EXPERIMENT COMPLETED")

    print("=" * 75)

    print("Reserved test set remains untouched.")


if __name__ == "__main__":
    main()

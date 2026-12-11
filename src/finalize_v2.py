import json
import inspect
import joblib

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold
)

from sklearn.calibration import CalibratedClassifierCV

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix,
    average_precision_score,
    roc_auc_score,
    brier_score_loss
)

from xgboost import XGBClassifier

from src.config import (
    ROOT,
    TARGET,
    ID_COL,
    RANDOM_STATE,
    MODELS_DIR
)

from src.data import load_raw, clean

from src.preprocessing import (
    get_column_types,
    build_preprocessor
)


FP_COST = 1.0
FN_COST = 5.0

CALIBRATION_FOLDS = 3


def create_calibrator(estimator):

    parameters = inspect.signature(
        CalibratedClassifierCV
    ).parameters

    kwargs = {

        "method": "sigmoid",

        "cv": StratifiedKFold(
            n_splits=CALIBRATION_FOLDS,
            shuffle=True,
            random_state=RANDOM_STATE
        ),

        "ensemble": True

    }

    if "estimator" in parameters:

        kwargs["estimator"] = estimator

    else:

        kwargs["base_estimator"] = estimator

    if "n_jobs" in parameters:

        kwargs["n_jobs"] = 1

    return CalibratedClassifierCV(**kwargs)


def calculate_cost(y_true, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    cost = (
        fp * FP_COST
        +
        fn * FN_COST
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

        "true_negative": int(tn),

        "false_positive": int(fp),

        "false_negative": int(fn),

        "true_positive": int(tp),

        "total_business_cost": float(cost)

    }


def main():

    print("=" * 75)

    print("FINALIZING CALIBRATED CUSTOMER CHURN MODEL V2")

    print("=" * 75)

    # -------------------------------------------------
    # 1. LOAD DATA
    # -------------------------------------------------

    print("\n1. LOADING DATA")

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

    print("Training observations:", len(X_train))
    print("Reserved test observations:", len(X_test))

    # -------------------------------------------------
    # 2. LOAD SELECTED HYPERPARAMETERS
    # -------------------------------------------------

    print("\n2. LOADING OPTIMIZED PARAMETERS")

    model_dir = MODELS_DIR / "optimized_v2"

    metadata_path = model_dir / "metadata.json"

    with open(
        metadata_path,
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    best_parameters = metadata["best_parameters"]

    print("Selected parameters:")

    for key, value in best_parameters.items():

        print(f"{key}: {value}")

    # -------------------------------------------------
    # 3. BUILD BASE PIPELINE
    # -------------------------------------------------

    numeric, categorical = get_column_types(X_train)

    base_pipeline = Pipeline(
        steps=[

            (
                "preprocessor",
                build_preprocessor(
                    numeric,
                    categorical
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

    base_pipeline.set_params(
        **best_parameters
    )

    # -------------------------------------------------
    # 4. BUILD SIGMOID CALIBRATED MODEL
    # -------------------------------------------------

    print("\n3. INITIALIZING SIGMOID CALIBRATION")

    calibrated_model = create_calibrator(
        base_pipeline
    )

    # -------------------------------------------------
    # 5. FIT FINAL MODEL
    # -------------------------------------------------

    print("\n4. FITTING CALIBRATED MODEL")

    calibrated_model.fit(
        X_train,
        y_train
    )

    print("Calibration fitting completed.")

    # -------------------------------------------------
    # 6. VERIFY PREDICTIONS
    # -------------------------------------------------

    print("\n5. VERIFYING MODEL OUTPUT")

    sample_probabilities = calibrated_model.predict_proba(
        X_train.head(20)
    )[:, 1]

    if not np.isfinite(sample_probabilities).all():

        raise ValueError("Invalid probability values detected.")

    if (
        (sample_probabilities < 0)
        |
        (sample_probabilities > 1)
    ).any():

        raise ValueError("Probabilities outside [0, 1].")

    print("Prediction verification passed.")

    print(
        "Sample probability range:",
        round(float(sample_probabilities.min()), 4),
        "-",
        round(float(sample_probabilities.max()), 4)
    )

    # -------------------------------------------------
    # 7. LOAD NESTED OOF PROBABILITIES
    # -------------------------------------------------

    print("\n6. LOADING NESTED OOF PROBABILITIES")

    output_dir = ROOT / "reports" / "optimization_v2"

    oof_path = (
        output_dir / "calibration_oof_predictions_v2.csv"
    )

    oof = pd.read_csv(oof_path)

    y_oof = oof["y_true"].to_numpy(dtype=int)

    probabilities = oof["sigmoid"].to_numpy(dtype=float)

    if not np.isfinite(probabilities).all():

        raise ValueError("Invalid OOF probabilities found.")

    print("OOF observations:", len(y_oof))

    print(
        "OOF PR-AUC:",
        round(
            average_precision_score(
                y_oof,
                probabilities
            ),
            5
        )
    )

    print(
        "OOF ROC-AUC:",
        round(
            roc_auc_score(
                y_oof,
                probabilities
            ),
            5
        )
    )

    # -------------------------------------------------
    # 8. SELECT COST-BASED THRESHOLD
    # -------------------------------------------------

    print("\n7. OPTIMIZING CLASSIFICATION THRESHOLD")

    thresholds = np.linspace(
        0.001,
        0.999,
        999
    )

    costs = []

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_oof,
            predictions,
            labels=[0, 1]
        ).ravel()

        total_cost = (
            fp * FP_COST
            +
            fn * FN_COST
        )

        costs.append(total_cost)

    costs = np.array(costs)

    minimum_cost = costs.min()

    best_indices = np.flatnonzero(
        costs == minimum_cost
    )

    best_threshold = float(
        thresholds[best_indices[-1]]
    )

    threshold_metrics = calculate_cost(
        y_oof,
        probabilities,
        best_threshold
    )

    print("Selected threshold:", round(best_threshold, 4))

    print("Minimum OOF cost:", minimum_cost)

    print("\nOOF threshold metrics:")

    for key, value in threshold_metrics.items():

        print(f"{key}: {value}")

    # -------------------------------------------------
    # 9. SAVE FINAL CALIBRATED MODEL
    # -------------------------------------------------

    print("\n8. SAVING FINAL MODEL")

    model_path = (
        model_dir / "calibrated_model.joblib"
    )

    joblib.dump(
        calibrated_model,
        model_path
    )

    print("Saved:", model_path)

    # -------------------------------------------------
    # 10. SAVE THRESHOLD CONFIGURATION
    # -------------------------------------------------

    threshold_config = {

        "model_version": "Optimized V2",

        "calibration_method": "sigmoid",

        "threshold": best_threshold,

        "cost_false_positive": FP_COST,

        "cost_false_negative": FN_COST,

        "selection_metric": "Minimum empirical OOF business cost",

        "threshold_selection_data": (
            "Nested cross-validation sigmoid-calibrated OOF predictions"
        ),

        "minimum_oof_cost": float(minimum_cost),

        "oof_threshold_metrics": threshold_metrics,

        "reserved_test_used": False

    }

    with open(
        model_dir / "threshold_config.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            threshold_config,
            file,
            indent=4
        )

    # -------------------------------------------------
    # 11. SAVE FINAL METADATA
    # -------------------------------------------------

    metadata["calibration_method"] = "sigmoid"

    metadata["model_artifact"] = "calibrated_model.joblib"

    metadata["threshold_artifact"] = "threshold_config.json"

    metadata["calibration_folds"] = CALIBRATION_FOLDS

    metadata["threshold"] = best_threshold

    metadata["threshold_selection_metrics"] = threshold_metrics

    with open(
        model_dir / "final_metadata.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
            default=str
        )

    # -------------------------------------------------
    # 12. FINAL SUMMARY
    # -------------------------------------------------

    print("\n" + "=" * 75)

    print("CALIBRATED V2 MODEL READY")

    print("=" * 75)

    print("Model: Tuned XGBoost")

    print("Calibration: Sigmoid")

    print("Classification threshold:", round(best_threshold, 4))

    print("Saved calibrated model:", model_path)

    print("Saved threshold:", model_dir / "threshold_config.json")

    print("\nThe reserved test dataset was not used for fitting.")

    print("=" * 75)


if __name__ == "__main__":
    main()

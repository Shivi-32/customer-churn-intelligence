import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from scipy.stats import loguniform, uniform

from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    RandomizedSearchCV,
    cross_validate,
    cross_val_predict
)
from sklearn.linear_model import LogisticRegression

from xgboost import XGBClassifier

from src.config import (
    TARGET,
    ID_COL,
    RANDOM_STATE,
    MODELS_DIR,
    ROOT
)

from src.data import load_raw, clean

from src.preprocessing import (
    get_column_types,
    build_preprocessor
)


N_ITER = 20

SEARCH_FOLDS = 4

EVALUATION_FOLDS = 5


def main():

    print("=" * 75)
    print("CUSTOMER CHURN - OPTIMIZED MODEL V2")
    print("=" * 75)

    # -------------------------------------------------
    # 1. LOAD AND PREPARE DATA
    # -------------------------------------------------

    print("\n1. DATA PREPARATION")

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
    print("Feature count:", X.shape[1])

    # -------------------------------------------------
    # 2. IDENTIFY FEATURE TYPES
    # -------------------------------------------------

    numeric_features, categorical_features = (
        get_column_types(X_train)
    )

    print("\nNumerical features:", len(numeric_features))
    print("Categorical features:", len(categorical_features))

    preprocessor = build_preprocessor(
        numeric_features,
        categorical_features
    )

    # -------------------------------------------------
    # 3. DEFINE BASE XGBOOST PIPELINE
    # -------------------------------------------------

    print("\n2. DEFINING XGBOOST PIPELINE")

    xgb_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),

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

    # -------------------------------------------------
    # 4. HYPERPARAMETER SEARCH SPACE
    # -------------------------------------------------

    parameter_distributions = {

        "classifier__n_estimators": [
            200, 300, 400, 500, 600
        ],

        "classifier__max_depth": [
            2, 3, 4, 5
        ],

        "classifier__learning_rate": loguniform(
            0.015,
            0.15
        ),

        "classifier__subsample": uniform(
            0.70,
            0.30
        ),

        "classifier__colsample_bytree": uniform(
            0.70,
            0.30
        ),

        "classifier__min_child_weight": [
            1, 3, 5, 7
        ],

        "classifier__gamma": [
            0, 0.05, 0.10, 0.20, 0.30
        ],

        "classifier__reg_alpha": loguniform(
            0.0001,
            1.0
        ),

        "classifier__reg_lambda": loguniform(
            0.5,
            10.0
        ),

        "classifier__scale_pos_weight": [
            1.0, 1.5, 2.0, 2.5, 3.0
        ]
    }

    # -------------------------------------------------
    # 5. RANDOMIZED SEARCH
    # -------------------------------------------------

    print("\n3. STARTING RANDOMIZED SEARCH")

    search_cv = StratifiedKFold(
        n_splits=SEARCH_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    search = RandomizedSearchCV(

        estimator=xgb_pipeline,

        param_distributions=parameter_distributions,

        n_iter=N_ITER,

        scoring="average_precision",

        cv=search_cv,

        refit=True,

        random_state=RANDOM_STATE,

        n_jobs=1,

        verbose=1,

        return_train_score=True,

        error_score="raise"
    )

    search.fit(
        X_train,
        y_train
    )

    print("\n4. HYPERPARAMETER SEARCH COMPLETED")

    print(
        "Best CV PR-AUC:",
        round(search.best_score_, 5)
    )

    print("\nBest parameters:")

    for parameter, value in search.best_params_.items():

        print(f"{parameter}: {value}")

    best_pipeline = search.best_estimator_

    # -------------------------------------------------
    # 6. SAVE SEARCH RESULTS
    # -------------------------------------------------

    print("\n5. SAVING SEARCH RESULTS")

    search_results = pd.DataFrame(
        search.cv_results_
    )

    search_results = search_results.sort_values(
        "rank_test_score"
    )

    # Keep the most useful columns.

    result_columns = [
        "rank_test_score",
        "mean_test_score",
        "std_test_score",
        "mean_train_score",
        "params"
    ]

    search_results = search_results[
        result_columns
    ]

    output_dir = ROOT / "reports" / "optimization_v2"

    model_dir = MODELS_DIR / "optimized_v2"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    model_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    search_results.to_csv(
        output_dir / "hyperparameter_search_results.csv",
        index=False
    )

    # -------------------------------------------------
    # 7. FIVE-FOLD MODEL ASSESSMENT
    # -------------------------------------------------

    print("\n6. FIVE-FOLD MODEL ASSESSMENT")

    evaluation_cv = StratifiedKFold(
        n_splits=EVALUATION_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    scoring = {

        "average_precision": "average_precision",

        "roc_auc": "roc_auc",

        "precision": "precision",

        "recall": "recall",

        "f1": "f1"

    }

    print("\nEvaluating tuned XGBoost...")

    xgb_scores = cross_validate(

        best_pipeline,

        X_train,

        y_train,

        cv=evaluation_cv,

        scoring=scoring,

        n_jobs=1,

        return_train_score=False,

        error_score="raise"
    )

    print("\nEvaluating Logistic Regression...")

    lr_pipeline = Pipeline(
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
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE
                )
            )
        ]
    )

    lr_scores = cross_validate(

        lr_pipeline,

        X_train,

        y_train,

        cv=evaluation_cv,

        scoring=scoring,

        n_jobs=1,

        return_train_score=False,

        error_score="raise"
    )

    # -------------------------------------------------
    # 8. COMPARISON TABLE
    # -------------------------------------------------

    comparison_rows = []

    for model_name, scores in [
        ("Tuned XGBoost V2", xgb_scores),
        ("Logistic Regression", lr_scores)
    ]:

        row = {"Model": model_name}

        for metric in scoring:

            key = f"test_{metric}"

            row[f"{metric}_mean"] = float(
                np.mean(scores[key])
            )

            row[f"{metric}_std"] = float(
                np.std(scores[key])
            )

        comparison_rows.append(row)

    comparison = pd.DataFrame(
        comparison_rows
    )

    print("\n7. MODEL COMPARISON")

    print(
        comparison.round(5).to_string(index=False)
    )

    comparison.to_csv(
        output_dir / "model_comparison_v2.csv",
        index=False
    )

    # -------------------------------------------------
    # 9. GENERATE OUT-OF-FOLD PREDICTIONS
    # -------------------------------------------------

    print("\n8. GENERATING V2 OOF PREDICTIONS")

    oof_probabilities = cross_val_predict(

        best_pipeline,

        X_train,

        y_train,

        cv=evaluation_cv,

        method="predict_proba",

        n_jobs=1
    )[:, 1]

    if not np.isfinite(oof_probabilities).all():

        raise ValueError(
            "Invalid OOF probabilities detected."
        )

    oof_df = pd.DataFrame({

        "y_true": y_train.to_numpy(),

        "oof_probability": oof_probabilities

    })

    oof_df.to_csv(
        output_dir / "oof_predictions_v2.csv",
        index=False
    )

    print("OOF predictions saved.")

    # -------------------------------------------------
    # 10. SAVE OPTIMIZED PIPELINE
    # -------------------------------------------------

    print("\n9. SAVING OPTIMIZED MODEL")

    model_path = model_dir / "best_model.joblib"

    joblib.dump(
        best_pipeline,
        model_path
    )

    print("Saved:", model_path)

    # -------------------------------------------------
    # 11. SAVE MODEL METADATA
    # -------------------------------------------------

    metadata = {

        "model_version": "Optimized V2",

        "selected_model": "XGBoost",

        "selection_metric": "Average Precision",

        "search_method": "RandomizedSearchCV",

        "search_iterations": N_ITER,

        "search_cv_folds": SEARCH_FOLDS,

        "evaluation_cv_folds": EVALUATION_FOLDS,

        "random_state": RANDOM_STATE,

        "training_rows": len(X_train),

        "reserved_test_rows": len(X_test),

        "feature_columns": list(X.columns),

        "numeric_features": numeric_features,

        "categorical_features": categorical_features,

        "best_parameters": search.best_params_,

        "best_search_cv_score": float(search.best_score_),

        "test_set_used_during_optimization": False

    }

    with open(
        model_dir / "metadata.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
            default=lambda value: (
                value.item()
                if hasattr(value, "item")
                else str(value)
            )
        )

    # -------------------------------------------------
    # 12. SAVE ASSESSMENT SUMMARY
    # -------------------------------------------------

    summary = {

        "model_version": "Optimized V2",

        "search_best_cv_pr_auc": float(search.best_score_),

        "xgboost_assessment": {

            metric: {

                "mean": float(
                    xgb_scores[f"test_{metric}"].mean()
                ),

                "std": float(
                    xgb_scores[f"test_{metric}"].std()
                )

            }

            for metric in scoring

        },

        "logistic_regression_assessment": {

            metric: {

                "mean": float(
                    lr_scores[f"test_{metric}"].mean()
                ),

                "std": float(
                    lr_scores[f"test_{metric}"].std()
                )

            }

            for metric in scoring

        },

        "oof_average_precision": float(
            np.mean(
                comparison[
                    comparison["Model"] == "Tuned XGBoost V2"
                ]["average_precision_mean"]
            )
        )

    }

    with open(
        output_dir / "optimization_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    # -------------------------------------------------
    # 13. FINAL SUMMARY
    # -------------------------------------------------

    print("\n" + "=" * 75)

    print("OPTIMIZED V2 TRAINING COMPLETED")

    print("=" * 75)

    print("Model:", "XGBoost")

    print("Best search PR-AUC:", round(search.best_score_, 5))

    print("\nSaved artifacts:")

    print("models/optimized_v2/best_model.joblib")

    print("models/optimized_v2/metadata.json")

    print("reports/optimization_v2/hyperparameter_search_results.csv")

    print("reports/optimization_v2/model_comparison_v2.csv")

    print("reports/optimization_v2/oof_predictions_v2.csv")

    print("reports/optimization_v2/optimization_summary.json")

    print("\nThe reserved test set was not used during optimization.")

    print("=" * 75)


if __name__ == "__main__":
    main()

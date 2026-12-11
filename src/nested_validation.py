import json

import numpy as np
import pandas as pd

from scipy.stats import loguniform, uniform

from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    RandomizedSearchCV
)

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
INNER_FOLDS = 3
N_ITER = 10


def main():

    print("=" * 75)
    print("OPTIMIZED V2 - NESTED CROSS VALIDATION")
    print("=" * 75)

    # -----------------------------------------
    # 1. LOAD DATA
    # -----------------------------------------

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

    print("\nTraining observations:", len(X_train))
    print("Reserved test observations:", len(X_test))

    numeric, categorical = get_column_types(X_train)

    # -----------------------------------------
    # 2. SEARCH SPACE
    # -----------------------------------------

    parameter_distributions = {

        "classifier__n_estimators": [200, 300, 400, 500, 600],

        "classifier__max_depth": [2, 3, 4, 5],

        "classifier__learning_rate": loguniform(0.015, 0.15),

        "classifier__subsample": uniform(0.70, 0.30),

        "classifier__colsample_bytree": uniform(0.70, 0.30),

        "classifier__min_child_weight": [1, 3, 5, 7],

        "classifier__gamma": [0, 0.05, 0.10, 0.20, 0.30],

        "classifier__reg_alpha": loguniform(0.0001, 1.0),

        "classifier__reg_lambda": loguniform(0.5, 10.0),

        "classifier__scale_pos_weight": [1.0, 1.5, 2.0, 2.5, 3.0]

    }

    # -----------------------------------------
    # 3. OUTER CROSS VALIDATION
    # -----------------------------------------

    outer_cv = StratifiedKFold(
        n_splits=OUTER_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    oof_probabilities = np.full(
        len(X_train),
        np.nan
    )

    fold_results = []

    selected_parameters = []

    print("\nStarting nested cross-validation...")

    for fold, (train_idx, valid_idx) in enumerate(
        outer_cv.split(X_train, y_train),
        start=1
    ):

        print("\n" + "-" * 65)

        print(f"OUTER FOLD {fold}/{OUTER_FOLDS}")

        X_outer_train = X_train.iloc[train_idx]

        X_outer_valid = X_train.iloc[valid_idx]

        y_outer_train = y_train.iloc[train_idx]

        y_outer_valid = y_train.iloc[valid_idx]

        # -------------------------------------
        # 4. INNER MODEL SEARCH
        # -------------------------------------

        pipeline = Pipeline(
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

        inner_cv = StratifiedKFold(
            n_splits=INNER_FOLDS,
            shuffle=True,
            random_state=RANDOM_STATE + fold
        )

        search = RandomizedSearchCV(

            estimator=pipeline,

            param_distributions=parameter_distributions,

            n_iter=N_ITER,

            scoring="average_precision",

            cv=inner_cv,

            refit=True,

            random_state=RANDOM_STATE + fold,

            n_jobs=1,

            verbose=0,

            error_score="raise"

        )

        search.fit(
            X_outer_train,
            y_outer_train
        )

        # -------------------------------------
        # 5. OUTER VALIDATION PREDICTIONS
        # -------------------------------------

        probabilities = search.predict_proba(
            X_outer_valid
        )[:, 1]

        oof_probabilities[valid_idx] = probabilities

        fold_ap = average_precision_score(
            y_outer_valid,
            probabilities
        )

        fold_roc = roc_auc_score(
            y_outer_valid,
            probabilities
        )

        fold_brier = brier_score_loss(
            y_outer_valid,
            probabilities
        )

        print(
            "Inner best PR-AUC:",
            round(search.best_score_, 5)
        )

        print(
            "Outer validation PR-AUC:",
            round(fold_ap, 5)
        )

        print(
            "Outer validation ROC-AUC:",
            round(fold_roc, 5)
        )

        print(
            "Outer validation Brier Score:",
            round(fold_brier, 5)
        )

        fold_results.append({

            "fold": fold,

            "training_rows": len(X_outer_train),

            "validation_rows": len(X_outer_valid),

            "inner_best_pr_auc": search.best_score_,

            "outer_pr_auc": fold_ap,

            "outer_roc_auc": fold_roc,

            "outer_brier_score": fold_brier

        })

        selected_parameters.append({

            "fold": fold,

            "parameters": {

                key: (
                    value.item()
                    if isinstance(value, np.generic)
                    else value
                )

                for key, value in search.best_params_.items()

            }

        })

    # -----------------------------------------
    # 6. VERIFY OOF COMPLETENESS
    # -----------------------------------------

    if np.isnan(oof_probabilities).any():

        raise ValueError(
            "Some training observations have no OOF prediction."
        )

    # -----------------------------------------
    # 7. AGGREGATE RESULTS
    # -----------------------------------------

    print("\n" + "=" * 75)

    print("NESTED CROSS VALIDATION RESULTS")

    print("=" * 75)

    fold_df = pd.DataFrame(fold_results)

    print(
        fold_df.round(5).to_string(index=False)
    )

    pooled_ap = average_precision_score(
        y_train,
        oof_probabilities
    )

    pooled_roc = roc_auc_score(
        y_train,
        oof_probabilities
    )

    pooled_brier = brier_score_loss(
        y_train,
        oof_probabilities
    )

    pooled_log_loss = log_loss(
        y_train,
        oof_probabilities,
        labels=[0, 1]
    )

    summary = {

        "model": "Optimized XGBoost V2",

        "outer_folds": OUTER_FOLDS,

        "inner_folds": INNER_FOLDS,

        "iterations_per_inner_search": N_ITER,

        "pooled_oof_pr_auc": float(pooled_ap),

        "pooled_oof_roc_auc": float(pooled_roc),

        "pooled_oof_brier_score": float(pooled_brier),

        "pooled_oof_log_loss": float(pooled_log_loss),

        "mean_outer_pr_auc": float(
            fold_df["outer_pr_auc"].mean()
        ),

        "std_outer_pr_auc": float(
            fold_df["outer_pr_auc"].std()
        ),

        "mean_outer_roc_auc": float(
            fold_df["outer_roc_auc"].mean()
        ),

        "reserved_test_used": False

    }

    print("\nPOOLED OUT-OF-FOLD METRICS")

    for key, value in summary.items():

        print(f"{key}: {value}")

    # -----------------------------------------
    # 8. SAVE OOF PREDICTIONS
    # -----------------------------------------

    output_dir = ROOT / "reports" / "optimization_v2"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    oof_df = pd.DataFrame({

        "row_index": X_train.index.to_numpy(),

        "y_true": y_train.to_numpy(),

        "oof_probability": oof_probabilities

    })

    oof_df.to_csv(
        output_dir / "nested_oof_predictions_v2.csv",
        index=False
    )

    fold_df.to_csv(
        output_dir / "nested_cv_fold_results.csv",
        index=False
    )

    with open(
        output_dir / "nested_cv_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    with open(
        output_dir / "nested_cv_parameters.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            selected_parameters,
            file,
            indent=4
        )

    print("\nSaved artifacts:")

    print("nested_oof_predictions_v2.csv")

    print("nested_cv_fold_results.csv")

    print("nested_cv_summary.json")

    print("nested_cv_parameters.json")

    print("\n" + "=" * 75)

    print("NESTED CROSS VALIDATION COMPLETED")

    print("=" * 75)

    print("Every training observation received exactly one OOF prediction.")

    print("The reserved test dataset remains untouched.")


if __name__ == "__main__":
    main()

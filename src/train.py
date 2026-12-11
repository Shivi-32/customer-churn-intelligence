import json
import joblib
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate,
    cross_val_predict
)
from sklearn.pipeline import Pipeline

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


def main():

    print("=" * 70)
    print("CUSTOMER CHURN - MACHINE LEARNING MODEL TRAINING")
    print("=" * 70)

    # -------------------------------------------------
    # 1. LOAD DATA
    # -------------------------------------------------

    df = clean(load_raw())

    X = df.drop(
        columns=[TARGET, ID_COL],
        errors="ignore"
    )

    y = df[TARGET].astype(int)

    print("\n1. DATA PREPARATION")

    print("Dataset shape:", df.shape)
    print("Feature count:", X.shape[1])

    # -------------------------------------------------
    # 2. IDENTIFY FEATURE TYPES
    # -------------------------------------------------

    numeric_features, categorical_features = get_column_types(X)

    print("\nNumerical features:", numeric_features)
    print("\nCategorical features:", categorical_features)

    print("\nNumerical feature count:", len(numeric_features))
    print("Categorical feature count:", len(categorical_features))

    # -------------------------------------------------
    # 3. TRAIN-TEST SPLIT
    # -------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE
    )

    print("\n2. TRAIN-TEST SPLIT")

    print("Training observations:", len(X_train))
    print("Testing observations:", len(X_test))

    print(
        "Training churn percentage:",
        round(y_train.mean() * 100, 2)
    )

    print(
        "Testing churn percentage:",
        round(y_test.mean() * 100, 2)
    )

    # -------------------------------------------------
    # 4. MODEL DEFINITIONS
    # -------------------------------------------------

    negative_count = int((y_train == 0).sum())
    positive_count = int((y_train == 1).sum())

    scale_pos_weight = negative_count / positive_count

    models = {

        "Dummy Classifier": DummyClassifier(
            strategy="prior"
        ),

        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),

        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            min_child_weight=3,
            reg_lambda=2,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=0
        )
    }

    # -------------------------------------------------
    # 5. CROSS VALIDATION
    # -------------------------------------------------

    cv = StratifiedKFold(
        n_splits=5,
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

    results = []

    print("\n3. FIVE-FOLD CROSS VALIDATION")
    print("\nTraining models. Please wait...\n")

    for name, model in models.items():

        print(f"Evaluating: {name}")

        preprocessor = build_preprocessor(
            numeric_features,
            categorical_features
        )

        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", model)
            ]
        )

        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            return_train_score=False,
            error_score="raise"
        )

        results.append({
            "Model": name,

            "PR_AUC_Mean": scores[
                "test_average_precision"
            ].mean(),

            "PR_AUC_Std": scores[
                "test_average_precision"
            ].std(),

            "ROC_AUC_Mean": scores[
                "test_roc_auc"
            ].mean(),

            "Precision_Mean": scores[
                "test_precision"
            ].mean(),

            "Recall_Mean": scores[
                "test_recall"
            ].mean(),

            "F1_Mean": scores[
                "test_f1"
            ].mean()
        })

    # -------------------------------------------------
    # 6. MODEL COMPARISON
    # -------------------------------------------------

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="PR_AUC_Mean",
        ascending=False
    ).reset_index(drop=True)

    print("\n4. CROSS-VALIDATION RESULTS")

    print(
        results_df.round(4).to_string(index=False)
    )

    # -------------------------------------------------
    # 7. SELECT BEST MODEL
    # -------------------------------------------------

    best_model_name = results_df.iloc[0]["Model"]

    best_model = models[best_model_name]

    print("\n5. SELECTED MODEL")
    print("Best model based on mean CV PR-AUC:", best_model_name)

    # -------------------------------------------------
    # 8. GENERATE OUT-OF-FOLD PREDICTIONS
    # -------------------------------------------------

    print("\n6. GENERATING OUT-OF-FOLD PREDICTIONS")

    best_pipeline = Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor(
                    numeric_features,
                    categorical_features
                )
            ),
            ("classifier", best_model)
        ]
    )

    oof_probabilities = cross_val_predict(
        best_pipeline,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=1
    )[:, 1]

    oof_df = pd.DataFrame({
        "y_true": y_train.to_numpy(),
        "oof_probability": oof_probabilities
    })

    reports_dir = ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    oof_df.to_csv(
        reports_dir / "oof_predictions.csv",
        index=False
    )

    print("OOF predictions saved.")

    # -------------------------------------------------
    # 9. FIT FINAL MODEL ON TRAINING DATA
    # -------------------------------------------------

    print("\n7. FITTING FINAL MODEL ON TRAINING DATA")

    best_pipeline.fit(X_train, y_train)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODELS_DIR / "best_model.joblib"

    joblib.dump(
        best_pipeline,
        model_path
    )

    print("Model saved:", model_path)

    # -------------------------------------------------
    # 10. SAVE METADATA
    # -------------------------------------------------

    metadata = {

        "selected_model": best_model_name,

        "selection_metric": "5-fold cross-validation average precision",

        "random_state": RANDOM_STATE,

        "test_size": 0.20,

        "training_rows": len(X_train),

        "testing_rows": len(X_test),

        "feature_count": X.shape[1],

        "feature_columns": list(X.columns),

        "numeric_features": numeric_features,

        "categorical_features": categorical_features,

        "positive_class": 1,

        "negative_class": 0,

        "cv_folds": 5,

        "cv_results": results_df.to_dict(orient="records")
    }

    with open(
        MODELS_DIR / "metadata.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    # -------------------------------------------------
    # 11. SAVE CV RESULTS
    # -------------------------------------------------

    results_df.to_csv(
        reports_dir / "model_cv_results.csv",
        index=False
    )

    # -------------------------------------------------
    # 12. SUMMARY
    # -------------------------------------------------

    print("\n" + "=" * 70)
    print("MODEL TRAINING COMPLETED")
    print("=" * 70)

    print("Selected model:", best_model_name)

    print(
        "Cross-validation PR-AUC:",
        round(
            float(results_df.iloc[0]["PR_AUC_Mean"]),
            4
        )
    )

    print("\nSaved artifacts:")

    print("models/best_model.joblib")
    print("models/metadata.json")
    print("reports/oof_predictions.csv")
    print("reports/model_cv_results.csv")

    print("\nThe test dataset has NOT been used for model selection.")
    print("=" * 70)


if __name__ == "__main__":
    main()

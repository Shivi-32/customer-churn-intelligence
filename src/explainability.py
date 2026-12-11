import json

import joblib
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.sparse import issparse
from sklearn.model_selection import train_test_split

from src.config import (
    TARGET,
    ID_COL,
    RANDOM_STATE,
    MODELS_DIR,
    ROOT
)

from src.data import load_raw, clean


def to_dense(data):

    if issparse(data):
        return data.toarray()

    return np.asarray(data)


def normalize_shap_output(explanation):

    values = np.asarray(explanation.values)
    base_values = np.asarray(explanation.base_values)

    # Select the positive-class output if SHAP returns
    # separate outputs for both classes.

    if values.ndim == 3:

        values = values[:, :, 1]

    if base_values.ndim == 2:

        base_values = base_values[:, 1]

    elif base_values.ndim == 0:

        base_values = np.repeat(
            base_values,
            values.shape[0]
        )

    elif base_values.ndim == 1 and len(base_values) == 1:

        base_values = np.repeat(
            base_values,
            values.shape[0]
        )

    return values, base_values


def main():

    print("=" * 70)
    print("CUSTOMER CHURN - SHAP EXPLAINABILITY")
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
    # 2. RECREATE TRAIN-TEST SPLIT
    # -------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE
    )

    # -------------------------------------------------
    # 3. LOAD SAVED MODEL
    # -------------------------------------------------

    pipeline = joblib.load(
        MODELS_DIR / "best_model.joblib"
    )

    preprocessor = pipeline.named_steps["preprocessor"]

    classifier = pipeline.named_steps["classifier"]

    with open(
        MODELS_DIR / "threshold_config.json",
        encoding="utf-8"
    ) as file:

        threshold_config = json.load(file)

    threshold = threshold_config["threshold"]

    # -------------------------------------------------
    # 4. SELECT BACKGROUND AND EXPLANATION DATA
    # -------------------------------------------------

    print("\n1. PREPARING EXPLANATION DATA")

    background_raw = X_train.sample(
        n=min(100, len(X_train)),
        random_state=RANDOM_STATE
    )

    explanation_raw = X_test.sample(
        n=min(300, len(X_test)),
        random_state=RANDOM_STATE
    )

    background = to_dense(
        preprocessor.transform(background_raw)
    )

    explanation_data = to_dense(
        preprocessor.transform(explanation_raw)
    )

    feature_names = (
        preprocessor
        .get_feature_names_out()
        .tolist()
    )

    print("Background observations:", len(background))
    print("Explained observations:", len(explanation_data))
    print("Transformed features:", len(feature_names))

    # Save raw background observations for later
    # interactive explanations in the application.

    background_raw.to_csv(
        reports_dir / "shap_background_raw.csv",
        index=False
    )

    # -------------------------------------------------
    # 5. CREATE SHAP EXPLAINER
    # -------------------------------------------------

    print("\n2. INITIALIZING SHAP TREE EXPLAINER")

    explainer = shap.TreeExplainer(
        classifier,
        data=background,
        feature_perturbation="interventional",
        model_output="probability"
    )

    print("Explainer initialized.")

    # -------------------------------------------------
    # 6. CALCULATE SHAP VALUES
    # -------------------------------------------------

    print("\n3. COMPUTING SHAP VALUES")

    explanation = explainer(
        explanation_data
    )

    shap_values, base_values = normalize_shap_output(
        explanation
    )

    print("SHAP calculation completed.")

    # -------------------------------------------------
    # 7. VERIFY SHAP ADDITIVITY
    # -------------------------------------------------

    predicted_probabilities = classifier.predict_proba(
        explanation_data
    )[:, 1]

    reconstructed_probabilities = (
        base_values + shap_values.sum(axis=1)
    )

    max_error = np.max(
        np.abs(
            reconstructed_probabilities
            - predicted_probabilities
        )
    )

    print("\n4. SHAP ADDITIVITY VERIFICATION")

    print(
        "Maximum absolute reconstruction error:",
        f"{max_error:.10f}"
    )

    if max_error > 1e-4:

        raise RuntimeError(
            "SHAP values do not reconstruct the model "
            "probabilities within the required tolerance."
        )

    print("SHAP additivity verification passed.")

    # -------------------------------------------------
    # 8. GLOBAL FEATURE IMPORTANCE
    # -------------------------------------------------

    print("\n5. GLOBAL FEATURE IMPORTANCE")

    importance = pd.DataFrame({

        "Feature": feature_names,

        "Mean_Absolute_SHAP": np.mean(
            np.abs(shap_values),
            axis=0
        )

    })

    importance = importance.sort_values(
        "Mean_Absolute_SHAP",
        ascending=False
    ).reset_index(drop=True)

    print(
        importance.head(20).round(6).to_string(index=False)
    )

    importance.to_csv(
        reports_dir / "shap_feature_importance.csv",
        index=False
    )

    # -------------------------------------------------
    # 9. SHAP SUMMARY PLOT
    # -------------------------------------------------

    print("\n6. GENERATING GLOBAL SHAP VISUALIZATIONS")

    shap.summary_plot(
        shap_values,
        explanation_data,
        feature_names=feature_names,
        max_display=20,
        show=False
    )

    plt.title("SHAP Global Feature Impact")

    plt.savefig(
        figures_dir / "16_shap_summary_beeswarm.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # -------------------------------------------------
    # 10. SHAP IMPORTANCE BAR PLOT
    # -------------------------------------------------

    shap.summary_plot(
        shap_values,
        explanation_data,
        feature_names=feature_names,
        plot_type="bar",
        max_display=20,
        show=False
    )

    plt.title("Mean Absolute SHAP Feature Importance")

    plt.savefig(
        figures_dir / "17_shap_feature_importance.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # -------------------------------------------------
    # 11. LOCAL EXPLANATIONS
    # -------------------------------------------------

    print("\n7. GENERATING INDIVIDUAL EXPLANATIONS")

    test_probabilities = pipeline.predict_proba(
        X_test
    )[:, 1]

    test_predictions = (
        test_probabilities >= threshold
    ).astype(int)

    actual_values = y_test.to_numpy()

    raw_indices = explanation_raw.index

    local_records = []

    # Find the highest-risk customer.

    high_risk_raw = explanation_raw.index[
        np.argmax(predicted_probabilities)
    ]

    # Identify an actual churner who was missed,
    # if one exists in the explanation sample.

    explanation_actual = actual_values[
        X_test.index.get_indexer(raw_indices)
    ]

    missed_candidates = np.where(
        (explanation_actual == 1)
        &
        (predicted_probabilities < threshold)
    )[0]

    high_risk_idx = int(
        np.argmax(predicted_probabilities)
    )

    selected_cases = [
        (
            "highest_risk_customer",
            high_risk_idx,
            18
        )
    ]

    if len(missed_candidates) > 0:

        missed_idx = int(
            missed_candidates[
                np.argmin(
                    predicted_probabilities[missed_candidates]
                )
            ]
        )

        selected_cases.append(
            (
                "missed_churn_customer",
                missed_idx,
                19
            )
        )

    else:

        lowest_risk_idx = int(
            np.argmin(predicted_probabilities)
        )

        selected_cases.append(
            (
                "lowest_risk_customer",
                lowest_risk_idx,
                19
            )
        )

    for case_name, idx, figure_number in selected_cases:

        local_values = shap_values[idx]

        local_base = float(base_values[idx])

        local_probability = float(
            predicted_probabilities[idx]
        )

        original_row = explanation_raw.iloc[idx]

        top_indices = np.argsort(
            np.abs(local_values)
        )[::-1][:10]

        top_features = []

        for feature_idx in top_indices:

            top_features.append({

                "feature": feature_names[feature_idx],

                "transformed_value": float(
                    explanation_data[idx, feature_idx]
                ),

                "shap_contribution": float(
                    local_values[feature_idx]
                )

            })

        local_records.append({

            "case": case_name,

            "actual_churn": int(
                explanation_actual[idx]
            ),

            "predicted_probability": local_probability,

            "classification_threshold": threshold,

            "predicted_churn": int(
                local_probability >= threshold
            ),

            "base_probability": local_base,

            "original_customer_features": (
                original_row.to_dict()
            ),

            "top_shap_contributions": top_features

        })

        waterfall_explanation = shap.Explanation(

            values=local_values,

            base_values=local_base,

            data=explanation_data[idx],

            feature_names=feature_names

        )

        plt.figure(figsize=(10, 7))

        shap.plots.waterfall(
            waterfall_explanation,
            max_display=15,
            show=False
        )

        plt.title(
            f"SHAP Explanation: {case_name}"
        )

        plt.savefig(
            figures_dir
            / f"{figure_number}_shap_{case_name}.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

        print(f"\nCase: {case_name}")

        print(
            "Predicted churn probability:",
            round(local_probability, 4)
        )

        print(
            "Actual churn:",
            int(explanation_actual[idx])
        )

        print("Top contributing features:")

        for feature in top_features[:5]:

            print(
                feature["feature"],
                "->",
                round(feature["shap_contribution"], 5)
            )

    # -------------------------------------------------
    # 12. SAVE LOCAL EXPLANATIONS
    # -------------------------------------------------

    with open(
        reports_dir / "shap_local_explanations.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            local_records,
            file,
            indent=4,
            default=str
        )

    # -------------------------------------------------
    # 13. SAVE SHAP METADATA
    # -------------------------------------------------

    shap_metadata = {

        "explainer": "SHAP TreeExplainer",

        "model": "XGBoost",

        "explained_output": "Positive-class predicted probability",

        "feature_perturbation": "interventional",

        "background_observations": len(background),

        "explained_observations": len(explanation_data),

        "transformed_feature_count": len(feature_names),

        "maximum_additivity_error": float(max_error),

        "additivity_verified": True,

        "threshold": threshold

    }

    with open(
        reports_dir / "shap_metadata.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            shap_metadata,
            file,
            indent=4
        )

    print("\n8. SAVED SHAP ARTIFACTS")

    print("reports/shap_feature_importance.csv")
    print("reports/shap_local_explanations.json")
    print("reports/shap_background_raw.csv")
    print("reports/shap_metadata.json")

    print("\nFigures:")

    print("16_shap_summary_beeswarm.png")
    print("17_shap_feature_importance.png")
    print("18_shap_highest_risk_customer.png")
    print("19_shap_missed_churn_customer.png")

    print("\n" + "=" * 70)
    print("SHAP EXPLAINABILITY COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()

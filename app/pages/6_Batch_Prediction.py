import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from app.common import (
    load_model,
    load_threshold,
    load_metadata,
    load_dataset,
    page_header,
    assign_segments
)

from src.config import TARGET, ID_COL


st.set_page_config(
    page_title="Batch Prediction",
    page_icon="📂",
    layout="wide"
)

page_header(
    "Batch Customer Prediction",
    "Upload customer records to generate churn predictions and prioritization reports."
)

model = load_model()

threshold_config = load_threshold()

metadata = load_metadata()

reference_data = load_dataset()

threshold = float(threshold_config["threshold"])

feature_columns = metadata["feature_columns"]

numeric_features = metadata["numeric_features"]

categorical_features = metadata["categorical_features"]


# -------------------------------------------------
# 1. DOWNLOAD TEMPLATE
# -------------------------------------------------

st.subheader("Upload Customer Data")

template = reference_data.drop(
    columns=[TARGET],
    errors="ignore"
).head(5)

st.download_button(
    "Download CSV Template",
    data=template.to_csv(index=False).encode("utf-8"),
    file_name="customer_churn_template.csv",
    mime="text/csv"
)

uploaded_file = st.file_uploader(
    "Upload customer CSV",
    type=["csv"]
)


# -------------------------------------------------
# 2. VALIDATE UPLOADED DATA
# -------------------------------------------------

def validate_input(data):

    data = data.copy()

    if TARGET in data.columns:

        raise ValueError(
            "The uploaded file contains the target column Churn. "
            "Remove it before prediction to prevent target leakage."
        )

    missing_columns = [
        col for col in feature_columns
        if col not in data.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    allowed_columns = set(feature_columns) | {ID_COL}

    unexpected_columns = [
        col for col in data.columns
        if col not in allowed_columns
    ]

    if unexpected_columns:

        raise ValueError(
            f"Unexpected columns found: {unexpected_columns}"
        )

    if data.empty:

        raise ValueError("The uploaded CSV contains no customer records.")

    if len(data) > 100000:

        raise ValueError(
            "Maximum supported batch size is 100,000 records."
        )

    # Preserve customer identifiers.

    if ID_COL in data.columns:

        identifiers = data[ID_COL].copy()

    else:

        identifiers = pd.Series(
            [
                f"Customer-{i + 1:05d}"
                for i in range(len(data))
            ]
        )

    # Keep only the model's original features.

    features = data[feature_columns].copy()

    # Numerical validation.

    for col in numeric_features:

        original = features[col]

        converted = pd.to_numeric(
            original,
            errors="coerce"
        )

        invalid = original.notna() & converted.isna()

        if invalid.any():

            raise ValueError(
                f"Column '{col}' contains invalid numerical values."
            )

        if np.isinf(converted.dropna()).any():

            raise ValueError(
                f"Column '{col}' contains infinite values."
            )

        features[col] = converted

    # Categorical cleaning.

    for col in categorical_features:

        features[col] = features[col].map(
            lambda value:
                str(value).strip()
                if pd.notna(value)
                else np.nan
        )

    return identifiers, features


# -------------------------------------------------
# 3. PROCESS BATCH
# -------------------------------------------------

if uploaded_file is not None:

    try:

        uploaded_data = pd.read_csv(uploaded_file)

        st.write(
            f"Uploaded records: **{len(uploaded_data):,}**"
        )

        identifiers, features = validate_input(
            uploaded_data
        )

        st.success("Input validation completed.")

        # Check unseen categorical levels.

        unknown_categories = {}

        for col in categorical_features:

            known = set(
                reference_data[col]
                .dropna()
                .astype(str)
                .unique()
            )

            uploaded = set(
                features[col]
                .dropna()
                .astype(str)
                .unique()
            )

            unknown = uploaded - known

            if unknown:

                unknown_categories[col] = sorted(unknown)

        if unknown_categories:

            st.warning(
                "Some categories were not observed in the training "
                "dataset. The model's OneHotEncoder ignores unseen "
                "categories. Review these inputs before interpretation."
            )

            st.json(unknown_categories)

        # Check numerical range.

        range_warnings = []

        for col in numeric_features:

            minimum = reference_data[col].min()

            maximum = reference_data[col].max()

            if (
                (features[col] < minimum).any()
                or
                (features[col] > maximum).any()
            ):

                range_warnings.append(col)

        if range_warnings:

            st.warning(
                "Values outside the historical training-data range "
                f"were detected in: {range_warnings}"
            )

        # Generate probabilities.

        probabilities = model.predict_proba(
            features
        )[:, 1]

        # Assign segments.

        segmented = assign_segments(
            features,
            probabilities,
            threshold
        )

        # Construct results.

        results = pd.DataFrame({

            "CustomerID": identifiers.to_numpy(),

            "ChurnProbability": probabilities,

            "PredictedChurn": (
                probabilities >= threshold
            ).astype(int),

            "RiskCategory": segmented[
                "CustomerSegment"
            ].to_numpy(),

            "RecommendedAction": segmented[
                "RecommendedAction"
            ].to_numpy()

        })

        results["ChurnProbability"] *= 100

        results = results.sort_values(
            "ChurnProbability",
            ascending=False
        ).reset_index(drop=True)

        results["PriorityRank"] = (
            np.arange(1, len(results) + 1)
        )

        # -------------------------------------------------
        # 4. SUMMARY
        # -------------------------------------------------

        st.divider()

        st.subheader("Batch Prediction Results")

        total = len(results)

        high_risk = (
            results["PredictedChurn"] == 1
        ).sum()

        medium_risk = (
            results["RiskCategory"] == "Medium Risk"
        ).sum()

        low_risk = (
            results["RiskCategory"] == "Low Risk"
        ).sum()

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Customers", f"{total:,}")

        col2.metric("Predicted High Risk", f"{high_risk:,}")

        col3.metric("Medium Risk", f"{medium_risk:,}")

        col4.metric("Low Risk", f"{low_risk:,}")

        st.divider()

        # -------------------------------------------------
        # 5. VISUALIZATION
        # -------------------------------------------------

        left, right = st.columns(2)

        with left:

            fig = px.histogram(
                results,
                x="ChurnProbability",
                nbins=25,
                title="Predicted Churn Probability Distribution"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        with right:

            distribution = (
                results["RiskCategory"]
                .value_counts()
                .reset_index()
            )

            fig = px.bar(
                distribution,
                x="RiskCategory",
                y="count",
                title="Customer Risk Distribution"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        # -------------------------------------------------
        # 6. CUSTOMER TABLE
        # -------------------------------------------------

        st.subheader("Prioritized Customer List")

        selected_categories = st.multiselect(
            "Filter risk categories",
            results["RiskCategory"].unique(),
            default=list(results["RiskCategory"].unique())
        )

        filtered = results[
            results["RiskCategory"].isin(
                selected_categories
            )
        ]

        st.dataframe(
            filtered,
            use_container_width=True,
            hide_index=True
        )

        # -------------------------------------------------
        # 7. DOWNLOAD RESULTS
        # -------------------------------------------------

        st.download_button(
            "Download Prediction Report",
            data=results.to_csv(index=False).encode("utf-8-sig"),
            file_name="customer_churn_predictions.csv",
            mime="text/csv",
            use_container_width=True
        )

        st.success(
            f"Successfully generated predictions for {total:,} customers."
        )

    except Exception as error:

        st.error(
            f"Unable to process uploaded file: {error}"
        )

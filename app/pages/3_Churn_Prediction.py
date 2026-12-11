import streamlit as st
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt

from app.dynamic_shap import build_dynamic_explainer, explain_customer

from app.common import (
    load_model,
    load_threshold,
    load_metadata,
    page_header,
    assign_segments
)

st.set_page_config(
    page_title="Churn Prediction",
    page_icon="🎯",
    layout="wide"
)

page_header(
    "Individual Customer Churn Prediction",
    "Enter customer information to estimate the probability of customer churn."
)

model = load_model()

threshold_config = load_threshold()

metadata = load_metadata()

threshold = float(threshold_config["threshold"])

st.info(
    f"Classification threshold: {threshold:.3f}. "
    "The threshold was selected using training out-of-fold predictions "
    "under illustrative business cost assumptions."
)

with st.form("customer_prediction_form"):

    st.subheader("Customer Information")

    col1, col2, col3 = st.columns(3)

    with col1:

        gender = st.selectbox(
            "Gender",
            ["Female", "Male"]
        )

        senior = st.selectbox(
            "Senior Citizen",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        partner = st.selectbox(
            "Has Partner",
            ["Yes", "No"]
        )

        dependents = st.selectbox(
            "Has Dependents",
            ["Yes", "No"]
        )

        tenure = st.slider(
            "Tenure (Months)",
            0,
            72,
            12
        )

    with col2:

        phone_service = st.selectbox(
            "Phone Service",
            ["Yes", "No"]
        )

        if phone_service == "No":

            multiple_lines = "No phone service"

            st.text_input(
                "Multiple Lines",
                value=multiple_lines,
                disabled=True
            )

        else:

            multiple_lines = st.selectbox(
                "Multiple Lines",
                ["No", "Yes"]
            )

        internet_service = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

        contract = st.selectbox(
            "Contract Type",
            [
                "Month-to-month",
                "One year",
                "Two year"
            ]
        )

        paperless = st.selectbox(
            "Paperless Billing",
            ["Yes", "No"]
        )

    with col3:

        payment = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

        monthly_charges = st.number_input(
            "Monthly Charges",
            min_value=18.25,
            max_value=118.75,
            value=70.35,
            step=0.50
        )

        total_charges = st.number_input(
            "Total Charges",
            min_value=0.0,
            max_value=8684.80,
            value=840.00,
            step=10.0
        )

    st.divider()

    st.subheader("Additional Services")

    if internet_service == "No":

        online_security = "No internet service"
        online_backup = "No internet service"
        device_protection = "No internet service"
        tech_support = "No internet service"
        streaming_tv = "No internet service"
        streaming_movies = "No internet service"

        st.caption(
            "Internet-related services are automatically set to "
            "'No internet service'."
        )

    else:

        service_col1, service_col2, service_col3 = st.columns(3)

        with service_col1:

            online_security = st.selectbox(
                "Online Security",
                ["No", "Yes"]
            )

            online_backup = st.selectbox(
                "Online Backup",
                ["No", "Yes"]
            )

        with service_col2:

            device_protection = st.selectbox(
                "Device Protection",
                ["No", "Yes"]
            )

            tech_support = st.selectbox(
                "Tech Support",
                ["No", "Yes"]
            )

        with service_col3:

            streaming_tv = st.selectbox(
                "Streaming TV",
                ["No", "Yes"]
            )

            streaming_movies = st.selectbox(
                "Streaming Movies",
                ["No", "Yes"]
            )

    submitted = st.form_submit_button(
        "Predict Customer Churn",
        use_container_width=True
    )


if submitted:

    customer = {

        "gender": gender,

        "SeniorCitizen": int(senior),

        "Partner": partner,

        "Dependents": dependents,

        "tenure": int(tenure),

        "PhoneService": phone_service,

        "MultipleLines": multiple_lines,

        "InternetService": internet_service,

        "OnlineSecurity": online_security,

        "OnlineBackup": online_backup,

        "DeviceProtection": device_protection,

        "TechSupport": tech_support,

        "StreamingTV": streaming_tv,

        "StreamingMovies": streaming_movies,

        "Contract": contract,

        "PaperlessBilling": paperless,

        "PaymentMethod": payment,

        "MonthlyCharges": float(monthly_charges),

        "TotalCharges": float(total_charges)

    }

    feature_columns = metadata["feature_columns"]

    input_df = pd.DataFrame(
        [customer],
        columns=feature_columns
    )

    probability = float(
        model.predict_proba(input_df)[0, 1]
    )

    prediction = int(
        probability >= threshold
    )

    segmented = assign_segments(
        input_df,
        np.array([probability]),
        threshold
    )

    risk_segment = segmented.iloc[0]["CustomerSegment"]

    recommended_action = segmented.iloc[0]["RecommendedAction"]

    st.divider()

    st.subheader("Prediction Results")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Churn Probability",
        f"{probability * 100:.2f}%"
    )

    col2.metric(
        "Predicted Status",
        "Likely to Churn" if prediction else "Likely to Stay"
    )

    col3.metric(
        "Risk Classification",
        risk_segment
    )

    st.progress(probability)

    if prediction == 1:

        st.error(
            "The model predicts that this customer is likely to churn."
        )

    else:

        st.success(
            "The model predicts that this customer is likely to stay."
        )

    st.subheader("Recommended Business Action")

    st.info(recommended_action)

    st.divider()

    st.subheader("Individual Prediction Explanation")

    st.markdown(
        "The following explanation shows how each customer feature "
        "contributes to the model's predicted churn probability."
    )

    try:

        with st.spinner("Calculating SHAP feature contributions..."):

            explainer, shap_features = build_dynamic_explainer(
                model,
                background_size=50
            )

            local_explanation = explain_customer(
                explainer,
                input_df,
                shap_features,
                permutations=5
            )

            shap_values = np.asarray(
                local_explanation.values
            ).reshape(-1)

            base_value = float(
                np.asarray(
                    local_explanation.base_values
                ).reshape(-1)[0]
            )

            reconstructed_probability = (
                base_value + shap_values.sum()
            )

            reconstruction_error = abs(
                reconstructed_probability - probability
            )

        # Individual SHAP visualization.

        st.markdown("#### Feature Contribution Breakdown")

        plt.figure(figsize=(10, 7))

        shap.plots.waterfall(
            local_explanation,
            max_display=12,
            show=False
        )

        st.pyplot(
            plt.gcf(),
            use_container_width=True
        )

        plt.close("all")

        # Tabular contribution summary.

        contribution_df = pd.DataFrame({

            "Feature": shap_features,

            "Customer Value": [
                input_df.iloc[0][col]
                for col in shap_features
            ],

            "SHAP Contribution": shap_values

        })

        contribution_df["Effect"] = np.where(
            contribution_df["SHAP Contribution"] > 0,
            "Increases churn probability",
            "Decreases churn probability"
        )

        contribution_df["Absolute Contribution"] = (
            contribution_df["SHAP Contribution"].abs()
        )

        contribution_df = contribution_df.sort_values(
            "Absolute Contribution",
            ascending=False
        )

        st.markdown("#### Most Influential Features")

        st.dataframe(
            contribution_df[
                [
                    "Feature",
                    "Customer Value",
                    "SHAP Contribution",
                    "Effect"
                ]
            ].head(10),
            use_container_width=True,
            hide_index=True
        )

        st.metric(
            "SHAP Reconstruction Error",
            f"{reconstruction_error:.8f}"
        )

        if reconstruction_error > 0.01:

            st.warning(
                "The SHAP approximation differs slightly from "
                "the model probability. Interpret contributions "
                "with this approximation error in mind."
            )

    except Exception as error:

        st.error(
            f"Unable to generate SHAP explanation: {error}"
        )


    st.subheader("Prediction Details")

    st.write(
        f"Classification threshold: {threshold:.3f}"
    )

    st.write(
        f"Customer tenure: {tenure} months"
    )

    st.write(
        f"Contract type: {contract}"
    )

    

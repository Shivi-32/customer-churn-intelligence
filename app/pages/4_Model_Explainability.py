import streamlit as st
import plotly.express as px

from app.common import (
    load_csv,
    load_json,
    show_figure,
    page_header
)

st.set_page_config(
    page_title="Model Explainability",
    page_icon="🔍",
    layout="wide"
)

page_header(
    "Model Explainability",
    "Explore the features influencing customer churn predictions."
)

# Global V2 SHAP importance.

st.subheader("Global Feature Importance")

importance = load_csv(
    "shap_feature_importance_v2.csv"
)

importance = importance.sort_values(
    "Mean_Absolute_SHAP",
    ascending=False
)

top_features = importance.head(15)

fig = px.bar(
    top_features.sort_values("Mean_Absolute_SHAP"),
    x="Mean_Absolute_SHAP",
    y="Feature",
    orientation="h",
    title="V2 Global SHAP Feature Importance"
)

fig.update_layout(
    xaxis_title="Mean Absolute SHAP Contribution",
    yaxis_title="Customer Feature"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

st.dataframe(
    top_features,
    use_container_width=True,
    hide_index=True
)

st.divider()

st.subheader("SHAP Analysis")

show_figure(
    "28_v2_shap_global_importance.png"
)

metadata = load_json(
    "shap_metadata_v2.json"
)

col1, col2, col3 = st.columns(3)

col1.metric(
    "Customers Explained",
    metadata["explained_observations"]
)

col2.metric(
    "SHAP Features",
    metadata["feature_count"]
)

col3.metric(
    "Execution Time",
    f"{metadata['explanation_time_seconds']:.2f}s"
)

st.divider()

st.subheader("Individual Customer Explanations")

st.markdown(
    """
    Individual explanations are generated dynamically on the
    Churn Prediction page.

    Select a customer, generate a prediction and inspect the
    SHAP waterfall chart to understand the model's reasoning.
    """
)

st.info(
    "Positive SHAP contributions increase predicted churn probability. "
    "Negative contributions decrease it."
)

import streamlit as st

from app.common import (
    load_dataset,
    load_metadata,
    load_threshold
)

st.set_page_config(
    page_title="Customer Churn Intelligence",
    page_icon="📊",
    layout="wide"
)

st.markdown(
    """
    <style>

    .main-title {
        font-size: 34px;
        font-weight: 650;
        margin-bottom: 5px;
    }

    .subtitle {
        font-size: 17px;
        color: #8b8b8b;
        margin-bottom: 25px;
    }

    .info-box {
        padding: 20px;
        border-radius: 12px;
        background: rgba(128, 128, 128, 0.08);
        margin-bottom: 15px;
    }

    </style>
    """,
    unsafe_allow_html=True
)

st.markdown(
    '<div class="main-title">Customer Churn Prediction & Intelligence Platform</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Machine Learning | Predictive Analytics | Explainable AI | Customer Intelligence</div>',
    unsafe_allow_html=True
)

st.divider()

st.header("Welcome to the Customer Intelligence Platform")

st.write(
    """
    This application uses Machine Learning to identify customers who may
    discontinue their services.

    It combines predictive modelling, customer analytics, explainable AI
    and rule-based segmentation to provide interpretable customer insights.
    """
)

df = load_dataset()

metadata = load_metadata()

threshold = load_threshold()

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Dataset Records",
    f"{len(df):,}"
)

col2.metric(
    "Historical Churn Rate",
    f"{df['Churn'].mean() * 100:.2f}%"
)

col3.metric(
    "Selected Model",
    metadata["selected_model"]
)

col4.metric(
    "Classification Threshold",
    f"{threshold['threshold']:.3f}"
)

st.divider()

st.header("Platform Modules")

modules = [

    (
        "📊 Business Overview",
        "Explore customer retention, historical churn patterns and customer risk segments."
    ),

    (
        "📈 Churn Analytics",
        "Investigate relationships between customer characteristics and churn."
    ),

    (
        "🎯 Churn Prediction",
        "Enter customer details and generate individual churn predictions."
    ),

    (
        "🔍 Model Explainability",
        "Explore global and individual SHAP explanations."
    ),

    (
        "📉 Model Performance",
        "Review evaluation metrics, calibration, lift, subgroup performance and robustness."
    )

]

for title, description in modules:

    with st.container(border=True):

        st.subheader(title)

        st.write(description)

st.divider()

st.header("Machine Learning Architecture")

st.code(
    """
Customer Dataset
       |
       v
Data Cleaning and Preprocessing
       |
       v
XGBoost Classification Pipeline
       |
       v
Churn Probability Prediction
       |
       v
Cost-Based Classification Threshold
       |
       v
Rule-Based Customer Segmentation
       |
       v
SHAP Explainability
       |
       v
Interactive Streamlit Application
    """,
    language="text"
)

st.divider()





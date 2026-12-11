import streamlit as st
import plotly.express as px

from app.common import (
    load_dataset,
    page_header
)

st.set_page_config(
    page_title="Churn Analytics",
    page_icon="📈",
    layout="wide"
)

page_header(
    "Customer Churn Analytics",
    "Explore customer characteristics and identify patterns associated with churn."
)

df = load_dataset()

col1, col2 = st.columns(2)

with col1:

    selected_feature = st.selectbox(
        "Select categorical feature",
        [
            "Contract",
            "InternetService",
            "PaymentMethod",
            "TechSupport",
            "OnlineSecurity",
            "PaperlessBilling",
            "Partner",
            "Dependents",
            "StreamingTV",
            "OnlineBackup"
        ]
    )

with col2:

    chart_type = st.selectbox(
        "Select visualization",
        ["Churn Rate", "Customer Count"]
    )

result = (
    df.groupby(selected_feature)["Churn"]
    .agg(["mean", "count"])
    .reset_index()
)

result["ChurnRate"] = result["mean"] * 100

st.subheader(f"{chart_type} by {selected_feature}")

if chart_type == "Churn Rate":

    fig = px.bar(
        result,
        x=selected_feature,
        y="ChurnRate",
        color="ChurnRate",
        text_auto=".2f"
    )

    fig.update_layout(
        yaxis_title="Churn Rate (%)"
    )

else:

    fig = px.bar(
        result,
        x=selected_feature,
        y="count",
        color="count",
        text_auto=True
    )

    fig.update_layout(
        yaxis_title="Number of Customers"
    )

st.plotly_chart(fig, use_container_width=True)

st.divider()

col1, col2 = st.columns(2)

with col1:

    st.subheader("Monthly Charges vs Churn")

    fig = px.histogram(
        df,
        x="MonthlyCharges",
        color="Churn",
        barmode="overlay",
        marginal="box",
        opacity=0.65
    )

    st.plotly_chart(fig, use_container_width=True)

with col2:

    st.subheader("Tenure vs Churn")

    fig = px.box(
        df,
        x="Churn",
        y="tenure",
        color="Churn",
        points=False
    )

    fig.update_layout(
        xaxis=dict(
            tickmode="array",
            tickvals=[0, 1],
            ticktext=["Retained", "Churned"]
        )
    )

    st.plotly_chart(fig, use_container_width=True)

st.divider()

st.subheader("Customer Behaviour Insights")

insights = [

    "Month-to-month customers have an observed churn rate of 42.71%.",

    "Customers with tenure between 0 and 12 months have an observed churn rate of 47.44%.",

    "Electronic check users have an observed churn rate of 45.29%.",

    "Customers without technical support have an observed churn rate of 41.64%.",

    "Fiber optic customers have an observed churn rate of 41.89%."

]

for insight in insights:

    st.markdown(f"- {insight}")



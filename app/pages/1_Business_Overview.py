import streamlit as st
import plotly.express as px

from app.common import (
    load_dataset,
    load_csv,
    page_header
)

st.set_page_config(
    page_title="Business Overview",
    page_icon="📊",
    layout="wide"
)

page_header(
    "Business Overview",
    "An overview of customer retention, churn behaviour and customer risk segments."
)

df = load_dataset()

total_customers = len(df)

churned = int(df["Churn"].sum())

retained = total_customers - churned

churn_rate = churned / total_customers

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Customers", f"{total_customers:,}")

col2.metric("Churned Customers", f"{churned:,}")

col3.metric("Retained Customers", f"{retained:,}")

col4.metric("Overall Churn Rate", f"{churn_rate * 100:.2f}%")

st.divider()

left, right = st.columns(2)

with left:

    st.subheader("Customer Retention Distribution")

    fig = px.pie(
        names=["Retained", "Churned"],
        values=[retained, churned],
        hole=0.55
    )

    st.plotly_chart(fig, use_container_width=True)

with right:

    st.subheader("Churn by Contract Type")

    contract = (
        df.groupby("Contract")["Churn"]
        .mean()
        .mul(100)
        .reset_index(name="ChurnRate")
    )

    fig = px.bar(
        contract,
        x="Contract",
        y="ChurnRate",
        text_auto=".2f",
        title="Customer Churn Rate by Contract"
    )

    fig.update_layout(yaxis_title="Churn Rate (%)")

    st.plotly_chart(fig, use_container_width=True)

st.divider()

st.subheader("Customer Tenure Analysis")

df["TenureGroup"] = __import__("pandas").cut(
    df["tenure"],
    bins=[-1, 12, 24, 48, 72],
    labels=["0-12 Months", "13-24 Months", "25-48 Months", "49-72 Months"]
)

tenure = (
    df.groupby("TenureGroup", observed=False)["Churn"]
    .mean()
    .mul(100)
    .reset_index(name="ChurnRate")
)

fig = px.bar(
    tenure,
    x="TenureGroup",
    y="ChurnRate",
    text_auto=".2f",
    title="Churn Across Customer Tenure"
)

st.plotly_chart(fig, use_container_width=True)

st.divider()

st.subheader("Customer Risk Segments")

st.caption(
    "The following segmentation statistics come from the held-out test sample, "
    "not the complete customer population."
)

try:

    segments = load_csv("segment_summary_v2.csv")

    col1, col2 = st.columns(2)

    with col1:

        fig = px.bar(
            segments,
            x="CustomerSegment",
            y="Customers",
            color="CustomerSegment",
            title="Customers by Risk Segment"
        )

        fig.update_layout(showlegend=False)

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        fig = px.bar(
            segments,
            x="CustomerSegment",
            y="ActualChurnRate",
            color="CustomerSegment",
            title="Actual Churn Rate by Segment (%)"
        )

        fig.update_layout(showlegend=False)

        st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        segments,
        use_container_width=True,
        hide_index=True
    )

except FileNotFoundError as error:

    st.warning(str(error))



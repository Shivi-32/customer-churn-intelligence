import streamlit as st
import pandas as pd
import plotly.express as px

from app.common import (
    load_csv,
    load_json,
    show_figure,
    page_header
)

st.set_page_config(
    page_title="Model Performance",
    page_icon="📊",
    layout="wide"
)

page_header(
    "Model Performance",
    "Evaluation of the baseline and optimized customer churn models."
)

# -------------------------------------------------
# 1. V1 VS V2 TEST COMPARISON
# -------------------------------------------------

report = load_json(
    "final_test_report_v1_v2.json"
)

comparison = load_csv(
    "final_test_comparison_v1_v2.csv"
)

st.subheader("Baseline V1 vs Optimized V2")

display_metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1",
    "PR_AUC",
    "ROC_AUC",
    "Brier_Score",
    "Log_Loss",
    "Business_Cost"
]

display = comparison[
    comparison["Metric"].isin(display_metrics)
].copy()

display.columns = [
    "Metric",
    "Baseline V1",
    "Optimized V2",
    "Difference"
]

st.dataframe(
    display.round(5),
    use_container_width=True,
    hide_index=True
)

v1 = report["v1"]
v2 = report["v2"]

col1, col2, col3 = st.columns(3)

col1.metric(
    "V1 PR-AUC",
    f"{v1['PR_AUC']:.4f}"
)

col2.metric(
    "V2 PR-AUC",
    f"{v2['PR_AUC']:.4f}"
)

col3.metric(
    "V2 Brier Score",
    f"{v2['Brier_Score']:.4f}"
)

# -------------------------------------------------
# 2. BOOTSTRAP CONFIDENCE INTERVALS
# -------------------------------------------------

st.divider()

st.subheader("Paired Bootstrap Comparison")

bootstrap = report["bootstrap"]

pr_ci = bootstrap["PR_AUC_difference_CI_95"]

roc_ci = bootstrap["ROC_AUC_difference_CI_95"]

col1, col2 = st.columns(2)

col1.metric(
    "PR-AUC Difference",
    f"{bootstrap['PR_AUC_difference_V2_minus_V1']:.5f}"
)

col1.write(
    f"95% CI: [{pr_ci[0]:.5f}, {pr_ci[1]:.5f}]"
)

col2.metric(
    "ROC-AUC Difference",
    f"{bootstrap['ROC_AUC_difference_V2_minus_V1']:.5f}"
)

col2.write(
    f"95% CI: [{roc_ci[0]:.5f}, {roc_ci[1]:.5f}]"
)

st.info(
    "Both confidence intervals include zero. The test results do not "
    "establish a statistically clear improvement in discrimination."
)

# -------------------------------------------------
# 3. PERFORMANCE CURVES
# -------------------------------------------------

st.divider()

st.subheader("Model Performance Comparison")

show_figure(
    "23_v1_v2_confusion_matrix.png"
)

col1, col2 = st.columns(2)

with col1:
    show_figure("24_v1_v2_roc_comparison.png")

with col2:
    show_figure("25_v1_v2_pr_comparison.png")

show_figure(
    "26_v1_v2_calibration.png"
)

# -------------------------------------------------
# 4. CALIBRATION COMPARISON
# -------------------------------------------------

st.divider()

st.subheader("Probability Calibration Experiments")

calibration = load_csv(
    "calibration_comparison_v2.csv"
)

st.dataframe(
    calibration.round(5),
    use_container_width=True,
    hide_index=True
)

# -------------------------------------------------
# 5. BUSINESS CAPACITY TARGETING
# -------------------------------------------------

st.divider()

st.subheader("Business Capacity-Based Targeting")

targeting = load_csv(
    "targeting_fold_summary_v2.csv"
)

st.dataframe(
    targeting.round(4),
    use_container_width=True,
    hide_index=True
)

targeting_plot = targeting.copy()

targeting_plot["Capacity (%)"] = (
    targeting_plot["capacity"] * 100
)

targeting_plot["Recall (%)"] = (
    targeting_plot["recall_mean"] * 100
)

fig = px.line(
    targeting_plot,
    x="Capacity (%)",
    y="Recall (%)",
    color="method",
    markers=True,
    title="Contact Capacity vs Churn Capture"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# -------------------------------------------------
# 6. V2 SUBGROUP ANALYSIS
# -------------------------------------------------

st.divider()

st.subheader("V2 Subgroup Performance")

subgroups = load_csv(
    "test_subgroup_analysis_v2.csv"
)

feature = st.selectbox(
    "Select customer group",
    subgroups["feature"].unique()
)

filtered = subgroups[
    subgroups["feature"] == feature
].copy()

st.dataframe(
    filtered.round(4),
    use_container_width=True,
    hide_index=True
)

fig = px.bar(
    filtered,
    x="group",
    y=["recall", "false_positive_rate"],
    barmode="group",
    title=f"Recall and False Positive Rate: {feature}"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# -------------------------------------------------
# 7. V2 ROBUSTNESS ANALYSIS
# -------------------------------------------------

st.divider()

st.subheader("V2 Robustness Experiments")

robustness = load_csv(
    "robustness_results_v2.csv"
)

st.dataframe(
    robustness.round(4),
    use_container_width=True,
    hide_index=True
)

corruption = robustness[
    robustness["experiment"] != "Baseline"
].copy()

fig = px.line(
    corruption,
    x="corruption_level",
    y="average_precision",
    color="experiment",
    markers=True,
    title="V2 Average Precision Under Input Corruption"
)

baseline_ap = float(
    robustness.loc[
        robustness["experiment"] == "Baseline",
        "average_precision"
    ].iloc[0]
)

fig.add_hline(
    y=baseline_ap,
    line_dash="dash",
    annotation_text="Baseline PR-AUC"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

st.divider()

st.subheader("Evaluation Summary")

st.write(
    f"Test observations: {report['test_observations']:,}"
)

st.write(
    f"Actual test churn rate: "
    f"{report['test_churn_rate'] * 100:.2f}%"
)

st.write(
    f"V1 threshold: {v1['Threshold']:.3f}"
)

st.write(
    f"V2 threshold: {v2['Threshold']:.3f}"
)

st.write(
    "False-positive cost: 1 relative unit"
)

st.write(
    "False-negative cost: 5 relative units"
)

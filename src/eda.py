import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from src.config import TARGET, FIGURES_DIR
from src.data import load_raw, clean


sns.set_theme(style="whitegrid")


def save_plot(filename):

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def main():

    df = clean(load_raw())

    df["ChurnLabel"] = df[TARGET].map({
        0: "No Churn",
        1: "Churn"
    })

    print("=" * 65)
    print("CUSTOMER CHURN - EXPLORATORY DATA ANALYSIS")
    print("=" * 65)

    # 1. Dataset information

    print("\n1. DATASET INFORMATION")
    print("Dataset shape:", df.shape)

    print("\nMissing values:")
    missing = df.isna().sum()
    print(missing[missing > 0].to_string() if missing.sum() else "No missing values.")

    print("\nChurn percentage:")
    print(
        (df[TARGET].value_counts(normalize=True) * 100)
        .round(2)
    )

    # 2. Churn distribution

    plt.figure(figsize=(8, 5))

    sns.countplot(
        data=df,
        x="ChurnLabel",
        order=["No Churn", "Churn"]
    )

    plt.title("Customer Churn Distribution")
    plt.xlabel("Customer Status")
    plt.ylabel("Number of Customers")

    save_plot("01_churn_distribution.png")

    # 3. Contract type vs churn

    contract_rates = (
        df.groupby("Contract")[TARGET]
        .agg(["mean", "count"])
        .reset_index()
    )

    contract_rates["ChurnRate"] = contract_rates["mean"] * 100

    print("\n2. CHURN BY CONTRACT TYPE")

    print(
        contract_rates[["Contract", "count", "ChurnRate"]]
        .round(2)
        .to_string(index=False)
    )

    plt.figure(figsize=(9, 5))

    sns.barplot(
        data=contract_rates,
        x="Contract",
        y="ChurnRate"
    )

    plt.title("Churn Rate by Contract Type")
    plt.xlabel("Contract Type")
    plt.ylabel("Churn Rate (%)")

    save_plot("02_contract_churn.png")

    # 4. Tenure group analysis

    df["TenureGroup"] = pd.cut(
        df["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=["0-12", "13-24", "25-48", "49-72"]
    )

    tenure_rates = (
        df.groupby("TenureGroup", observed=False)[TARGET]
        .mean()
        .mul(100)
        .reset_index(name="ChurnRate")
    )

    print("\n3. CHURN BY TENURE GROUP")
    print(tenure_rates.to_string(index=False))

    plt.figure(figsize=(9, 5))

    sns.barplot(
        data=tenure_rates,
        x="TenureGroup",
        y="ChurnRate"
    )

    plt.title("Churn Rate Across Customer Tenure")
    plt.xlabel("Tenure (Months)")
    plt.ylabel("Churn Rate (%)")

    save_plot("03_tenure_churn.png")

    # 5. Internet service vs churn

    internet_rates = (
        df.groupby("InternetService")[TARGET]
        .mean()
        .mul(100)
        .reset_index(name="ChurnRate")
    )

    print("\n4. CHURN BY INTERNET SERVICE")
    print(internet_rates.round(2).to_string(index=False))

    plt.figure(figsize=(9, 5))

    sns.barplot(
        data=internet_rates,
        x="InternetService",
        y="ChurnRate"
    )

    plt.title("Churn Rate by Internet Service")
    plt.xlabel("Internet Service")
    plt.ylabel("Churn Rate (%)")

    save_plot("04_internet_churn.png")

    # 6. Payment method vs churn

    payment_rates = (
        df.groupby("PaymentMethod")[TARGET]
        .mean()
        .mul(100)
        .reset_index(name="ChurnRate")
    )

    print("\n5. CHURN BY PAYMENT METHOD")
    print(payment_rates.round(2).to_string(index=False))

    plt.figure(figsize=(11, 6))

    sns.barplot(
        data=payment_rates,
        x="ChurnRate",
        y="PaymentMethod"
    )

    plt.title("Churn Rate by Payment Method")
    plt.xlabel("Churn Rate (%)")
    plt.ylabel("Payment Method")

    save_plot("05_payment_churn.png")

    # 7. Monthly charges distribution

    plt.figure(figsize=(10, 6))

    sns.histplot(
        data=df,
        x="MonthlyCharges",
        hue="ChurnLabel",
        stat="density",
        common_norm=False,
        element="step",
        bins=30
    )

    plt.title("Monthly Charges Distribution by Churn")
    plt.xlabel("Monthly Charges")
    plt.ylabel("Density")

    save_plot("06_monthly_charges.png")

    # 8. Tenure distribution

    plt.figure(figsize=(9, 6))

    sns.boxplot(
        data=df,
        x="ChurnLabel",
        y="tenure"
    )

    plt.title("Customer Tenure vs Churn")
    plt.xlabel("Customer Status")
    plt.ylabel("Tenure (Months)")

    save_plot("07_tenure_boxplot.png")

    # 9. Numerical correlation

    numeric_cols = [
        "SeniorCitizen",
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
        TARGET
    ]

    correlation = df[numeric_cols].corr()

    print("\n6. NUMERICAL CORRELATION MATRIX")
    print(correlation.round(3).to_string())

    plt.figure(figsize=(9, 7))

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        linewidths=0.5
    )

    plt.title("Numerical Feature Correlation Matrix")

    save_plot("08_correlation_heatmap.png")

    # 10. Numerical comparison by churn

    print("\n7. NUMERICAL FEATURES BY CUSTOMER STATUS")

    numeric_comparison = (
        df.groupby("ChurnLabel")[
            ["tenure", "MonthlyCharges", "TotalCharges"]
        ]
        .agg(["mean", "median"])
        .round(2)
    )

    print(numeric_comparison.to_string())

    # 11. Additional categorical analysis

    categorical_cols = [
        "Contract",
        "InternetService",
        "PaymentMethod",
        "PaperlessBilling",
        "TechSupport",
        "OnlineSecurity",
        "Partner",
        "Dependents"
    ]

    print("\n8. ADDITIONAL CATEGORICAL CHURN ANALYSIS")

    for col in categorical_cols:

        result = (
            df.groupby(col)[TARGET]
            .agg(["mean", "count"])
            .reset_index()
        )

        result["ChurnRate"] = result["mean"] * 100

        print(f"\n{col}")

        print(
            result[[col, "count", "ChurnRate"]]
            .round(2)
            .to_string(index=False)
        )

    print("\n" + "=" * 65)
    print("EDA COMPLETED SUCCESSFULLY")
    print("Visualizations saved in reports/figures/")
    print("=" * 65)


if __name__ == "__main__":
    main()

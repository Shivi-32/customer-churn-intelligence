import pandas as pd

from src.config import ID_COL, TARGET
from src.data import clean, load_raw


def main():

    raw = load_raw()

    print("=" * 60)
    print("CUSTOMER CHURN DATASET AUDIT")
    print("=" * 60)

    print("\n1. DATASET DIMENSIONS")
    print("Shape:", raw.shape)

    print("\n2. RAW DATA TYPES")
    print(raw.dtypes.to_string())

    df = clean(raw)

    print("\n3. MISSING VALUES AFTER TYPE CONVERSION")

    missing = df.isna().sum()

    print(
        missing[missing > 0].to_string()
        if missing.sum() > 0
        else "No missing values found."
    )

    print("\n4. TOTALCHARGES INVESTIGATION")

    blank = df[df["TotalCharges"].isna()]

    print("Rows with blank TotalCharges:", len(blank))

    if len(blank) > 0:

        print(
            "Tenure distribution:",
            blank["tenure"].value_counts().to_dict()
        )

        print(
            "Churn distribution:",
            blank[TARGET].value_counts().to_dict()
        )

    print("\n5. DUPLICATE INVESTIGATION")

    if ID_COL in df.columns:

        print(
            "Duplicate customer IDs:",
            df[ID_COL].duplicated().sum()
        )

        print(
            "Duplicate rows ignoring customer ID:",
            df.drop(columns=ID_COL).duplicated().sum()
        )

    else:
        print("Customer ID column not found.")

    print("\n6. TARGET DISTRIBUTION")

    print(
        df[TARGET]
        .value_counts()
        .rename(index={0: "No Churn", 1: "Churn"})
        .to_string()
    )

    print("\nTarget distribution in percentage:")

    print(
        (df[TARGET].value_counts(normalize=True) * 100)
        .round(2)
        .to_string()
    )

    print("\n7. CATEGORICAL FEATURE LEVELS")

    cat_cols = [
        c for c in df.columns
        if not pd.api.types.is_numeric_dtype(df[c])
        and c != ID_COL
    ]

    for col in cat_cols:

        print(f"\n{col}:")
        print(sorted(df[col].dropna().astype(str).unique()))

    print("\n8. NUMERICAL SUMMARY")

    numeric_cols = [
        "tenure",
        "MonthlyCharges",
        "TotalCharges"
    ]

    print(
        df[numeric_cols]
        .describe()
        .round(2)
        .to_string()
    )

    print("\n9. SENIOR CITIZEN VALUES")

    print(sorted(df["SeniorCitizen"].unique()))

    print("\n" + "=" * 60)
    print("DATASET AUDIT COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
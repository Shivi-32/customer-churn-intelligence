import pandas as pd

from src.config import DATA_PATH, TARGET


def load_raw(path=DATA_PATH) -> pd.DataFrame:

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path}")

    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    required_columns = ["TotalCharges", TARGET, "tenure"]

    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce"
    )

    df[TARGET] = (
        df[TARGET]
        .astype("string")
        .str.strip()
        .map({"No": 0, "Yes": 1})
    )

    if df[TARGET].isna().any():
        raise ValueError("Unexpected or missing target values.")

    missing_total = df["TotalCharges"].isna()

    if (df.loc[missing_total, "tenure"] != 0).any():
        raise ValueError(
            "Missing TotalCharges found for customers with non-zero tenure."
        )

    df.loc[missing_total, "TotalCharges"] = 0.0

    return df

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

MODELS_DIR = ROOT / "models"

FIGURES_DIR = ROOT / "reports" / "figures"

RANDOM_STATE = 42

TARGET = "Churn"

ID_COL = "customerID"
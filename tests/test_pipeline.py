import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split

from src.config import (
    TARGET,
    ID_COL,
    RANDOM_STATE,
    MODELS_DIR
)

from src.data import load_raw, clean

from src.preprocessing import (
    get_column_types,
    build_preprocessor
)


def test_feature_separation():

    df = clean(load_raw())

    X = df.drop(
        columns=[TARGET, ID_COL],
        errors="ignore"
    )

    assert ID_COL not in X.columns

    assert TARGET not in X.columns

    assert X.shape[1] == 19


def test_preprocessor_feature_types():

    df = clean(load_raw())

    X = df.drop(
        columns=[TARGET, ID_COL],
        errors="ignore"
    )

    numeric, categorical = get_column_types(X)

    assert len(numeric) == 4

    assert len(categorical) == 15


def test_preprocessing_does_not_learn_from_test_data():

    train = pd.DataFrame({

        "tenure": [1, 3, 5, 7],

        "Contract": [
            "Month-to-month",
            "One year",
            "Month-to-month",
            "Two year"
        ]

    })

    test = pd.DataFrame({

        "tenure": [100000],

        "Contract": ["Unseen Category"]

    })

    numeric, categorical = get_column_types(train)

    preprocessor = build_preprocessor(
        numeric,
        categorical
    )

    preprocessor.fit(train)

    original_median = (
        preprocessor
        .named_transformers_["numeric"]
        .named_steps["imputer"]
        .statistics_[0]
    )

    transformed = preprocessor.transform(test)

    assert original_median == 4.0

    assert transformed.shape[0] == 1

    assert np.isfinite(
        transformed.toarray()
        if hasattr(transformed, "toarray")
        else transformed
    ).all()


def test_saved_pipeline_exists():

    model_path = MODELS_DIR / "best_model.joblib"

    assert model_path.exists()


def test_saved_pipeline_has_expected_steps():

    pipeline = joblib.load(
        MODELS_DIR / "best_model.joblib"
    )

    assert "preprocessor" in pipeline.named_steps

    assert "classifier" in pipeline.named_steps


def test_saved_pipeline_generates_valid_probabilities():

    df = clean(load_raw())

    X = df.drop(
        columns=[TARGET, ID_COL],
        errors="ignore"
    )

    X_train, X_test, _, _ = train_test_split(
        X,
        df[TARGET],
        test_size=0.20,
        stratify=df[TARGET],
        random_state=RANDOM_STATE
    )

    pipeline = joblib.load(
        MODELS_DIR / "best_model.joblib"
    )

    probabilities = pipeline.predict_proba(
        X_test.head(20)
    )[:, 1]

    assert len(probabilities) == 20

    assert np.isfinite(probabilities).all()

    assert ((probabilities >= 0) & (probabilities <= 1)).all()

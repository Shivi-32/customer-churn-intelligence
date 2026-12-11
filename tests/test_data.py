import pandas as pd
import pytest

from src.data import load_raw, clean


def test_dataset_shape():

    raw = load_raw()

    assert raw.shape == (7043, 21)


def test_cleaning_removes_missing_values():

    raw = load_raw()

    df = clean(raw)

    assert df.isna().sum().sum() == 0


def test_target_encoding():

    df = clean(load_raw())

    assert set(df["Churn"].unique()) == {0, 1}


def test_total_charges_conversion():

    df = clean(load_raw())

    assert pd.api.types.is_numeric_dtype(
        df["TotalCharges"]
    )


def test_zero_tenure_missing_charges():

    raw = load_raw()

    df = clean(raw)

    assert (
        df.loc[df["tenure"] == 0, "TotalCharges"] == 0
    ).all()


def test_invalid_target_raises_error():

    raw = load_raw().head(2).copy()

    raw.loc[raw.index[0], "Churn"] = "Unknown"

    with pytest.raises(ValueError):

        clean(raw)


def test_missing_charges_nonzero_tenure_raises_error():

    raw = load_raw().head(5).copy()

    index = raw.index[raw["tenure"] > 0][0]

    raw.loc[index, "TotalCharges"] = ""

    with pytest.raises(ValueError):

        clean(raw)

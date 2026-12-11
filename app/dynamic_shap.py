import numpy as np
import pandas as pd
import shap

from sklearn.model_selection import train_test_split

from src.config import RANDOM_STATE, ID_COL, TARGET
from src.data import load_raw, clean
from src.preprocessing import get_column_types


def encode_for_shap(
    dataframe,
    numeric_features,
    categorical_features,
    category_maps
):

    encoded = dataframe.copy()

    for col in numeric_features:

        encoded[col] = pd.to_numeric(
            encoded[col],
            errors="coerce"
        )

    for col in categorical_features:

        mapping = category_maps[col]

        encoded[col] = encoded[col].map(
            lambda value: (
                mapping.get(str(value), -1)
                if pd.notna(value)
                else -1
            )
        ).astype(float)

    return encoded.astype(float)


def decode_for_model(
    encoded_data,
    feature_columns,
    numeric_features,
    categorical_features,
    reverse_maps
):

    values = np.asarray(
        encoded_data,
        dtype=float
    )

    if values.ndim == 1:

        values = values.reshape(1, -1)

    batch = pd.DataFrame(
        values,
        columns=feature_columns
    )

    for col in numeric_features:

        batch[col] = pd.to_numeric(
            batch[col],
            errors="coerce"
        )

    for col in categorical_features:

        reverse = reverse_maps[col]

        def decode(value):

            if not np.isfinite(value):
                return np.nan

            code = int(round(value))

            return reverse.get(code, np.nan)

        batch[col] = batch[col].map(decode)

    return batch


def build_dynamic_explainer(
    model,
    background_size=50
):

    df = clean(load_raw())

    X = df.drop(
        columns=[TARGET, ID_COL],
        errors="ignore"
    )

    y = df[TARGET]

    X_train, _ = train_test_split(
        X,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE
    )

    numeric_features, categorical_features = (
        get_column_types(X_train)
    )

    feature_columns = list(X_train.columns)

    background = X_train.sample(
        n=min(background_size, len(X_train)),
        random_state=RANDOM_STATE
    )

    # Create reversible categorical encodings.
    # These codes are used only for SHAP masking.
    # They are never passed directly into the trained model.

    category_maps = {}
    reverse_maps = {}

    for col in categorical_features:

        categories = sorted(
            X_train[col]
            .dropna()
            .astype(str)
            .unique()
        )

        category_maps[col] = {
            category: index
            for index, category in enumerate(categories)
        }

        reverse_maps[col] = {
            index: category
            for index, category in enumerate(categories)
        }

    background_encoded = encode_for_shap(
        background,
        numeric_features,
        categorical_features,
        category_maps
    )

    background_array = background_encoded.to_numpy(
        dtype=float
    )

    def predict_probability(masked_data):

        batch = decode_for_model(
            masked_data,
            feature_columns,
            numeric_features,
            categorical_features,
            reverse_maps
        )

        probabilities = model.predict_proba(
            batch
        )[:, 1]

        return probabilities

    masker = shap.maskers.Independent(
        background_array,
        max_samples=len(background_array)
    )

    explainer = shap.PermutationExplainer(
        predict_probability,
        masker,
        feature_names=feature_columns
    )

    # Store the encoding information for subsequent explanations.

    explainer._feature_columns = feature_columns

    explainer._numeric_features = numeric_features

    explainer._categorical_features = categorical_features

    explainer._category_maps = category_maps

    explainer._reverse_maps = reverse_maps

    return explainer, feature_columns


def explain_customer(
    explainer,
    customer,
    feature_columns,
    permutations=5
):

    customer = customer[feature_columns]

    encoded_customer = encode_for_shap(
        customer,
        explainer._numeric_features,
        explainer._categorical_features,
        explainer._category_maps
    )

    customer_array = encoded_customer.to_numpy(
        dtype=float
    )

    feature_count = len(feature_columns)

    max_evals = (
        2 * feature_count * permutations + 1
    )

    encoded_explanation = explainer(
        customer_array,
        max_evals=max_evals
    )

    row = encoded_explanation[0]

    # Restore original customer values for human-readable explanations.

    original_values = customer.iloc[0].to_numpy(
        dtype=object
    )

    base_value = float(
        np.asarray(row.base_values, dtype=float).reshape(-1)[0]
    )

    explanation = shap.Explanation(

        values=np.asarray(row.values).reshape(-1),

        base_values=np.asarray([base_value]),

        data=original_values,

        feature_names=feature_columns

    )

    # Store the scalar base value required by the waterfall plot.

    explanation.base_values = base_value

    return explanation

# Project decisions

This file records the main implementation choices that affect how the results should be read.

## Data handling

- The modelling target is `Churn`, encoded as `No = 0` and `Yes = 1`.
- `customerID` is excluded from the model features.
- `TotalCharges` is parsed as numeric. The 11 blank values occur on zero-tenure rows and are set to `0.0`; missing values for non-zero-tenure customers raise an error.
- Numeric and categorical preprocessing is kept in the scikit-learn pipeline so transformations are fitted on the training data.

## Model and threshold

- V1 is retained as the baseline comparison model. V2 uses the tuned XGBoost pipeline with sigmoid probability calibration.
- V2 calibration was compared with uncalibrated and isotonic alternatives using nested outer-fold validation.
- The V2 threshold of `0.173` was selected using calibrated out-of-fold training predictions and an assumed false-positive to false-negative cost ratio of `1:5`. These are relative units, not actual currency values.
- The Streamlit application loads `models/optimized_v2/calibrated_model.joblib` and the matching V2 threshold configuration.

## Evaluation caveats

- The V2 test split was not used for model fitting or threshold selection. It was later used for the final V1/V2 comparison and exploratory subgroup and robustness diagnostics. V1 had been evaluated on the test split earlier in development. These results should not be described as an untouched external validation.
- The paired bootstrap confidence intervals for PR-AUC and ROC-AUC differences include zero; the project therefore does not claim a statistically clear improvement in discrimination.
- Business cost calculations are illustrative. Real deployment would require measured intervention costs and business outcomes.
- SHAP values explain model behaviour and should not be interpreted as causal effects.

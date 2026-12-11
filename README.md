# Customer Churn Prediction & Intelligence Platform

I built this project to look at customer churn as more than a yes-or-no prediction problem. A useful churn model should estimate risk, give a reasonable explanation for its predictions, and help a team decide which customers to look at first when it cannot contact everyone.

This project brings those pieces together in a Streamlit application. It uses the IBM Telco Customer Churn sample dataset, compares a baseline model with an optimized and calibrated XGBoost model, and presents the results through customer analytics, individual predictions, SHAP explanations, segmentation, and batch scoring.

## What the application does

- **Business overview:** shows the dataset's churn rate and the distribution of model-based customer segments.
- **Churn analytics:** explores how churn varies across customer and service characteristics.
- **Individual prediction:** accepts customer details and returns an estimated churn probability, a risk category, and a suggested action.
- **Explainability:** shows global SHAP feature importance and a local explanation for an individual prediction.
- **Model performance:** compares the baseline and optimized models, and displays calibration, capacity-based targeting, subgroup, and robustness results.
- **Batch prediction:** accepts a CSV of customer records and produces churn predictions and segments in bulk.

The application loads the saved V2 calibrated model. It does not train a model when the app starts.

## Dataset

The project uses `data/WA_Fn-UseC_-Telco-Customer-Churn.csv`.

The supplied dataset contains 7,043 customer records and 21 columns, including the target column `Churn`. After excluding the customer ID and target, the model uses 19 customer features: 4 numeric and 15 categorical.

A small data-quality issue needed explicit handling: 11 rows have a blank `TotalCharges` value. Each of those rows has zero tenure, so the cleaning step converts `TotalCharges` to `0.0`. The cleaning code raises an error for missing `TotalCharges` on a customer with non-zero tenure rather than silently filling an unexpected value. The target is encoded as `No = 0` and `Yes = 1`.

The dataset file is included so the application and tests can run after setup. Check the dataset provider's terms before redistributing the data or using it outside this project.

## Modelling approach

### Baseline (V1)

The initial experiment compared a dummy classifier, logistic regression, random forest, and XGBoost using stratified five-fold cross-validation. XGBoost was selected based on average precision (PR-AUC). The baseline artifact and its threshold configuration are retained under `models/baseline_v1/`.

### Optimized and calibrated model (V2)

The second version uses an XGBoost pipeline with preprocessing kept inside the modelling pipeline. Hyperparameters were explored with randomized search. Model selection and evaluation also included a nested cross-validation experiment, with five outer folds and three inner folds.

Three probability approaches were compared: uncalibrated predictions, sigmoid calibration, and isotonic calibration. Sigmoid calibration was selected based on the outer-fold Brier score, with log loss as a secondary consideration. The final Streamlit application uses the sigmoid-calibrated artifact at `models/optimized_v2/calibrated_model.joblib`.

The V2 classification threshold is **0.173**. It was selected from calibrated out-of-fold training predictions using an illustrative cost ratio of 1 for a false positive and 5 for a false negative. These are relative cost units for comparing decisions; they are not measured financial values.

### Customer segments

The application uses probability thresholds and a few transparent customer attributes to create five segments:

| Segment | Rule |
|---|---|
| High Risk - Early Tenure | Churn probability is at least 0.173 and tenure is 12 months or less |
| High Risk - Month-to-Month | Churn probability is at least 0.173, tenure is over 12 months, and the contract is month-to-month |
| High Risk - Other | Churn probability is at least 0.173 and neither high-risk priority rule above applies |
| Medium Risk | Churn probability is at least 0.10 but below 0.173 |
| Low Risk | Churn probability is below 0.10 |

Each segment has a suggested follow-up action in the application. These are simple decision-support suggestions, not automatically executed retention actions.

## Test-set results

V1 and V2 were evaluated on the same held-out test partition of 1,409 customers. The observed churn rate in that partition was 26.54%.

| Metric | Baseline V1 | Optimized V2 |
|---|---:|---:|
| Accuracy | 0.7140 | 0.6913 |
| Precision | 0.4783 | 0.4576 |
| Recall | 0.8556 | 0.8797 |
| F1 score | 0.6136 | 0.6020 |
| PR-AUC / Average Precision | 0.6634 | 0.6665 |
| ROC-AUC | 0.8455 | 0.8476 |
| Brier score | 0.1613 | 0.1345 |
| Log loss | 0.4811 | 0.4131 |
| Illustrative business cost | 619 | 615 |

The result is a trade-off, not a clean win on every metric. V2 catches a slightly larger share of churners, but it also makes more false-positive predictions and has lower precision, accuracy, and F1 on this test split. Its probability estimates are better calibrated by the Brier score and log loss. Under the chosen illustrative cost assumptions, the test-set cost falls from 619 to 615 relative units, which is a small difference.

A paired stratified bootstrap was used to compare discrimination. The 95% confidence interval for the V2-minus-V1 PR-AUC difference was approximately **[-0.0046, 0.0112]**; the ROC-AUC difference interval was approximately **[-0.0015, 0.0061]**. Both intervals include zero, so these results do not establish a statistically clear improvement in discrimination.

### Calibration and contact capacity

The calibration experiment compared uncalibrated, sigmoid, and isotonic probabilities using nested outer-fold validation. Sigmoid had the best pooled out-of-fold Brier score and log loss among the three reported approaches, although its results were close to isotonic calibration.

The capacity-based targeting analysis ranks customers within each outer validation fold. This matters because predictions from separately trained fold models should not automatically be treated as one directly comparable score scale. The analysis reports the average precision, recall, lift, and illustrative cost when contacting the top 10%, 20%, or 30% of customers.

### A note about test-set use

The test partition was not used to fit the V2 model or select its classification threshold. The V2 model and threshold were frozen before its final comparison. However, the same test partition was subsequently used for the V1-versus-V2 comparison and exploratory subgroup and input-corruption diagnostics. V1 had also been evaluated during earlier development. For that reason, the subgroup and robustness results should be read as **exploratory diagnostics**, not as a fresh independent validation. The project does not claim an untouched external test evaluation.

## Explainability

SHAP is used for both global and individual explanations. The global V2 analysis was run on a sample of 30 customers with a background sample of 50 observations. The strongest average contributions in that analysis included contract type, tenure, internet service, online security, monthly charges, and payment method.

SHAP values describe how the model's output changes with the input features. They do not show that a feature causes a customer to churn. The individual explanation in the prediction page should be read as an explanation of the model, not as a reason or certainty about a real person's future decision.

## Screenshots and figures

A few of the experiment figures are included below. The full set is in `reports/figures/`.

**Churn distribution**

![Churn distribution](reports/figures/01_churn_distribution.png)

**V2 global SHAP feature importance**

![V2 SHAP feature importance](reports/figures/28_v2_shap_global_importance.png)

**V1 and V2 precision-recall curves**

![V1 vs V2 precision-recall curves](reports/figures/25_v1_v2_pr_comparison.png)

**V1 and V2 calibration**

![V1 vs V2 calibration](reports/figures/26_v1_v2_calibration.png)

## Run the application locally

The project was developed with Python 3.13.5. A virtual environment is recommended.

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/<your-repository>.git
cd customer-churn-intelligence
```

Replace the repository URL with your own GitHub URL.

### 2. Create and activate a virtual environment

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Start Streamlit

Run this from the project root:

```bash
streamlit run app/streamlit_app.py
```

Streamlit will print a local address in the terminal and usually open the application in your browser. Keep the project structure intact: the application reads the dataset, reports, figures, and saved model files using paths relative to the project root.

## Run the tests

```bash
python -m pytest tests -v
```

The included tests cover data cleaning, feature separation, preprocessing behaviour, saved model predictions, threshold handling, and customer segmentation. The test suite passed all 25 tests in the development environment.

## Project layout

```text
customer-churn-intelligence/
├── app/
│   ├── pages/                 # Streamlit application pages
│   ├── common.py              # Shared loading and display helpers
│   ├── dynamic_shap.py        # Individual SHAP explanation logic
│   └── streamlit_app.py       # Application entry point
├── data/                      # Dataset used by the project
├── models/
│   ├── baseline_v1/           # Baseline model and metadata
│   └── optimized_v2/          # Calibrated V2 model and metadata
├── reports/
│   ├── figures/               # EDA, evaluation, and SHAP figures
│   └── optimization_v2/       # V2 experiment outputs
├── src/                       # Data, training, evaluation, and analysis code
├── tests/                     # Automated tests
├── DECISIONS.md               # Modelling and implementation notes
├── requirements.txt           # Python dependencies
└── README.md
```

## Notes before reuse

- This is a project built and evaluated on a static sample dataset. It is not connected to a live telecom system.
- A random stratified split was used; there is no temporal validation in this project.
- The cost ratio used for threshold selection is an assumption. A real retention team would need to estimate its own intervention costs and the value of retaining a customer.
- Predictive risk is not the same as a customer's response to a retention campaign. This project does not estimate causal campaign uplift.
- Subgroup and robustness outputs use the held-out test partition and are exploratory, as described above.
- The saved `.joblib` files are included so the application can load the trained models. Load model files only from a source you trust. Serialized scikit-learn and XGBoost objects can also be sensitive to library-version changes; using compatible versions may be necessary if loading fails.
- No open-source license has been added. Add a license file before granting others explicit permission to reuse or distribute the project.


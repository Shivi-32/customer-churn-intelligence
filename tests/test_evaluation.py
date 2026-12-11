import json
import numpy as np
import pandas as pd

from src.config import ROOT, MODELS_DIR


def test_final_evaluation_results_exist():

    path = ROOT / "reports" / "final_test_results.json"

    assert path.exists()

    with open(path, encoding="utf-8") as file:

        results = json.load(file)

    assert results["test_observations"] == 1409


def test_final_metrics_are_valid():

    path = ROOT / "reports" / "final_test_results.json"

    with open(path, encoding="utf-8") as file:

        results = json.load(file)

    metrics = results["optimized_threshold_test_metrics"]

    for metric in [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
        "pr_auc",
        "brier_score"
    ]:

        assert np.isfinite(metrics[metric])

        assert 0 <= metrics[metric] <= 1


def test_confusion_matrix_counts_are_consistent():

    path = ROOT / "reports" / "final_test_results.json"

    with open(path, encoding="utf-8") as file:

        results = json.load(file)

    metrics = results["optimized_threshold_test_metrics"]

    total = (
        metrics["true_negative"]
        + metrics["false_positive"]
        + metrics["false_negative"]
        + metrics["true_positive"]
    )

    assert total == results["test_observations"]


def test_business_cost_calculation():

    path = ROOT / "reports" / "final_test_results.json"

    with open(path, encoding="utf-8") as file:

        results = json.load(file)

    metrics = results["optimized_threshold_test_metrics"]

    with open(
        MODELS_DIR / "threshold_config.json",
        encoding="utf-8"
    ) as file:

        config = json.load(file)

    expected_cost = (
        metrics["false_positive"]
        * config["cost_false_positive"]
        +
        metrics["false_negative"]
        * config["cost_false_negative"]
    )

    assert metrics["total_business_cost"] == expected_cost


def test_robustness_results_exist():

    results = pd.read_csv(
        ROOT / "reports" / "robustness_results.csv"
    )

    assert len(results) == 8

    assert results.isna().sum().sum() == 0

    assert results["average_precision"].between(0, 1).all()


def test_shap_additivity_verification():

    with open(
        ROOT / "reports" / "shap_metadata.json",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    assert metadata["additivity_verified"] is True

    assert metadata["maximum_additivity_error"] < 1e-4


def test_required_visualizations_exist():

    figures = ROOT / "reports" / "figures"

    required = [

        "12_test_confusion_matrix.png",

        "13_test_roc_curve.png",

        "14_test_pr_curve.png",

        "15_test_calibration.png",

        "16_shap_summary_beeswarm.png",

        "17_shap_feature_importance.png"

    ]

    for filename in required:

        assert (figures / filename).exists()

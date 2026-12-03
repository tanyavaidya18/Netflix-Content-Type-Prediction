import json

import numpy as np
import pytest

from preprocessing import CLASS_NAMES

EXPECTED = {"Logistic Regression", "Decision Tree", "Random Forest", "Gradient Boosting"}


def test_four_models_trained_and_best_selected(trained):
    _, metrics = trained
    assert set(metrics["models"]) == EXPECTED
    assert metrics["best_model"] in EXPECTED


def test_metrics_are_valid_probabilities(trained):
    _, metrics = trained
    for result in metrics["models"].values():
        for key in ("accuracy", "precision", "recall", "f1", "f1_macro"):
            assert 0.0 <= result[key] <= 1.0


def test_metrics_are_consistent_with_confusion_matrix(trained):
    """Accuracy/precision/recall must be reproducible from the confusion matrix."""
    _, metrics = trained
    for result in metrics["models"].values():
        (tn, fp), (fn, tp) = result["confusion_matrix"]
        assert tn + fp + fn + tp == metrics["n_test"]
        assert result["accuracy"] == pytest.approx((tn + tp) / metrics["n_test"])
        assert result["precision"] == pytest.approx(tp / (tp + fp))
        assert result["recall"] == pytest.approx(tp / (tp + fn))


def test_artifacts_saved_to_disk(trained):
    model_dir, _ = trained
    assert (model_dir / "best_model.joblib").exists()
    saved = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))
    assert saved["class_names"] == CLASS_NAMES


def test_leakage_demo_is_near_perfect_and_primary_is_not_trivial(trained):
    _, metrics = trained
    leaky = metrics["ablation"]["with_duration"]["models"]["Random Forest"]["accuracy"]
    primary = metrics["ablation"]["primary"]["models"]["Random Forest"]["accuracy"]
    assert leaky >= 0.999
    assert 0.9 < primary < 1.0


def test_classification_report_supports_add_up(trained):
    _, metrics = trained
    report = metrics["models"][metrics["best_model"]]["classification_report"]
    assert sum(report[c]["support"] for c in CLASS_NAMES) == metrics["n_test"]
    assert np.isclose(report["accuracy"], metrics["models"][metrics["best_model"]]["accuracy"])

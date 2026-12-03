"""Shared fixtures. A small, fast model is trained once into a temporary folder,
so the tests never touch (or depend on) the real files in model/."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from preprocessing import clean_data, find_dataset, load_data  # noqa: E402
from train_model import run_training  # noqa: E402


@pytest.fixture(scope="session")
def data_path():
    return find_dataset()


@pytest.fixture(scope="session")
def raw_df(data_path):
    return load_data(data_path)


@pytest.fixture(scope="session")
def clean_df(raw_df):
    return clean_data(raw_df)


@pytest.fixture(scope="session")
def trained(tmp_path_factory, data_path):
    """Train once (fast mode, 2-fold CV) and return (model_dir, metrics)."""
    base = tmp_path_factory.mktemp("artifacts")
    model_dir, reports_dir = base / "model", base / "reports"
    metrics = run_training(
        data_path=data_path,
        model_dir=model_dir,
        reports_dir=reports_dir,
        cv_folds=2,
        fast=True,
        verbose=False,
    )
    return model_dir, metrics

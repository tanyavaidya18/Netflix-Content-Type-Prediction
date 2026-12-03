"""Streamlit application tests using Streamlit's built-in AppTest runner."""

import pytest
from streamlit.testing.v1 import AppTest

from pathlib import Path

ROOT_APP = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture()
def app(trained, monkeypatch, data_path):
    model_dir, _ = trained
    monkeypatch.setenv("CTP_MODEL_DIR", str(model_dir))
    monkeypatch.setenv("CTP_DATA_PATH", str(data_path))
    at = AppTest.from_file(ROOT_APP, default_timeout=120)
    at.run()
    return at


def test_home_page_loads_without_errors(app):
    assert not app.exception
    assert any("Content Type Prediction" in m.value for m in app.markdown)
    assert len(app.metric) >= 4


@pytest.mark.parametrize("page", ["Home", "Prediction", "Model Performance", "Dataset Insights", "How It Works"])
def test_every_page_renders(app, page):
    app.sidebar.radio[0].set_value(page).run()
    assert not app.exception


def test_prediction_page_returns_a_result(app):
    app.sidebar.radio[0].set_value("Prediction").run()
    app.text_input[0].set_value("Money Heist")
    app.selectbox[0].set_value("TV-MA")
    app.multiselect[1].set_value(["Crime", "Dramas"])
    app.button[0].click().run()
    assert not app.exception
    html = " ".join(m.value for m in app.markdown)
    assert "Predicted type" in html
    assert "Model probability" in html


def test_minimal_prediction_form_does_not_crash(app):
    app.sidebar.radio[0].set_value("Prediction").run()
    app.checkbox[0].set_value(False)
    app.number_input[0].set_value(2019)
    app.button[0].click().run()
    assert not app.exception

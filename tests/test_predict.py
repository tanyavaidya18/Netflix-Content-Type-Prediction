import pytest

from predict import build_input_frame, load_model, predict_content_type

TV_LIKE = {
    "title": "Money Heist",
    "country": "Spain",
    "release_year": 2017,
    "date_added": "2019-12-01",
    "rating": "TV-MA",
    "genres": ["Crime", "Dramas", "International"],
}
MOVIE_LIKE = {
    "director": "Kirsten Johnson",
    "country": ["United States"],
    "release_year": 2020,
    "date_added": "2021-09-25",
    "rating": "PG-13",
    "genres": "Documentaries",
}


def test_saved_model_loads_and_has_both_classes(trained):
    model_dir, _ = trained
    model = load_model(model_dir)
    assert set(model.classes_) == {"Movie", "TV Show"}


def test_missing_model_gives_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="train_model.py"):
        load_model(tmp_path)


def test_prediction_output_structure(trained):
    model_dir, _ = trained
    result = predict_content_type(TV_LIKE, model_dir=model_dir)
    assert set(result) == {"prediction", "confidence", "probabilities", "note"}
    assert result["prediction"] in {"Movie", "TV Show"}
    assert 0.5 <= result["confidence"] <= 1.0
    assert sum(result["probabilities"].values()) == pytest.approx(1.0)


def test_prediction_is_deterministic(trained):
    model_dir, _ = trained
    first = predict_content_type(MOVIE_LIKE, model_dir=model_dir)
    second = predict_content_type(MOVIE_LIKE, model_dir=model_dir)
    assert first == second


def test_obvious_examples_are_classified_sensibly(trained):
    model_dir, _ = trained
    assert predict_content_type(MOVIE_LIKE, model_dir=model_dir)["prediction"] == "Movie"


def test_prediction_works_with_only_one_field(trained):
    model_dir, _ = trained
    assert predict_content_type({"rating": "TV-Y7"}, model_dir=model_dir)["prediction"] in {"Movie", "TV Show"}


@pytest.mark.parametrize(
    "bad_input",
    [{}, {"release_year": "abc"}, {"release_year": 1500}, {"date_added": "not a date", "rating": "PG"}, "text"],
)
def test_invalid_input_is_rejected(bad_input):
    with pytest.raises(ValueError):
        build_input_frame(bad_input)


def test_duration_cannot_be_used_as_an_input():
    frame = build_input_frame({**TV_LIKE, "duration": "3 Seasons"})
    assert frame["duration"].isna().all()

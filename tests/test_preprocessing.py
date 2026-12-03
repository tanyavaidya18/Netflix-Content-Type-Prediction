import pytest
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

from preprocessing import (
    FEATURE_SCENARIOS,
    TARGET,
    build_preprocessor,
    engineer_features,
    make_pipeline,
    normalize_genre,
    split_features_target,
)


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Horror Movies", "Horror"),
        ("TV Horror", "Horror"),
        ("International TV Shows", "International"),
        ("Kids' TV", "Kids"),
        ("Anime Series", "Anime"),
        ("Stand-Up Comedy", "Stand-Up Comedy"),
        ("Dramas", "Dramas"),
        ("TV Shows", ""),
    ],
)
def test_genre_normalisation_removes_type_words(raw, expected):
    assert normalize_genre(raw) == expected


def test_target_and_id_are_never_features(clean_df):
    X, y = split_features_target(clean_df)
    assert TARGET not in X.columns
    assert "show_id" not in X.columns
    assert len(X) == len(y)


def test_engineered_features_do_not_contain_target(clean_df):
    X, _ = split_features_target(clean_df)
    feats = engineer_features(X)
    assert TARGET not in feats.columns
    assert "TV" not in " ".join(feats["genres_text"].tolist()).replace("TV-", "")


def test_primary_scenario_excludes_duration():
    spec = FEATURE_SCENARIOS["primary"]
    assert "duration_value" not in spec["numeric"]
    assert "duration_is_minutes" not in spec["numeric"]
    assert "duration_value" in FEATURE_SCENARIOS["with_duration"]["numeric"]


def test_preprocessor_output_shape_and_no_nan(clean_df):
    X, _ = split_features_target(clean_df)
    feats = engineer_features(X)
    matrix = build_preprocessor("primary").fit_transform(feats)
    assert matrix.shape[0] == len(X)
    assert matrix.shape[1] > 20
    assert not (matrix.data != matrix.data).any()  # no NaN values


def test_stratified_split_keeps_class_ratio(clean_df):
    X, y = split_features_target(clean_df)
    _, _, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    overall = (y == "TV Show").mean()
    assert abs((y_train == "TV Show").mean() - overall) < 0.01
    assert abs((y_test == "TV Show").mean() - overall) < 0.01


def test_pipeline_fits_and_handles_unseen_categories(clean_df):
    X, y = split_features_target(clean_df)
    pipe = make_pipeline(LogisticRegression(max_iter=500), "primary").fit(X, y)
    new = X.head(2).copy()
    new["rating"] = "BRAND-NEW-RATING"
    new["country"] = "Atlantis"
    assert len(pipe.predict(new)) == 2

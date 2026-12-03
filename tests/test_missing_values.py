import numpy as np
import pandas as pd

from preprocessing import clean_data, engineer_features, missing_value_report


def make_frame():
    return pd.DataFrame(
        {
            "show_id": ["s1", "s2", "s2", "s4", "s5"],
            "type": ["Movie", "TV Show", "TV Show", "tv show", "Documentary"],
            "title": ["A", "B", "B", None, "E"],
            "director": ["Not Given", "Jane Doe", "Jane Doe", "", "X"],
            "country": [None, "India", "India", "Unknown", "Spain"],
            "date_added": ["9/25/2021", None, None, "garbage", "1/2/2020"],
            "release_year": [2020, 2019, 2019, "bad", 2000],
            "rating": ["PG", None, None, "74 min", "TV-MA"],
            "duration": ["90 min", "1 Season", "1 Season", None, "2 Seasons"],
            "listed_in": ["Dramas", "TV Dramas", "TV Dramas", None, "Comedies"],
        }
    )


def test_placeholders_become_real_missing_values():
    cleaned = clean_data(make_frame())
    assert cleaned["director"].isna().sum() >= 2  # "Not Given" and ""
    assert cleaned["country"].isna().sum() >= 2   # None and "Unknown"


def test_duplicates_and_invalid_targets_are_removed():
    cleaned = clean_data(make_frame())
    assert cleaned["show_id"].is_unique
    assert set(cleaned["type"]) <= {"Movie", "TV Show"}
    assert "s5" not in set(cleaned["show_id"])  # "Documentary" is not a valid type


def test_duration_typed_into_rating_is_repaired():
    cleaned = clean_data(make_frame())
    row = cleaned[cleaned["show_id"] == "s4"].iloc[0]
    assert pd.isna(row["rating"])
    assert row["duration"] == "74 min"


def test_missing_value_report_counts_placeholders(raw_df):
    report = missing_value_report(raw_df).set_index("column")
    assert report.loc["director", "total_missing"] >= report.loc["director", "literal_missing"]
    assert (report["total_missing"] >= 0).all()


def test_feature_engineering_survives_missing_data():
    frame = clean_data(make_frame()).drop(columns=["type"])
    feats = engineer_features(frame)
    assert len(feats) == len(frame)
    assert np.isfinite(feats["n_genres"]).all()


def test_all_empty_row_does_not_crash():
    empty = pd.DataFrame([{}])
    feats = engineer_features(empty)
    assert feats.shape[0] == 1
    assert feats["genres_text"].iloc[0] == ""

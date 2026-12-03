import pandas as pd
import pytest

from preprocessing import CLASS_NAMES, TARGET, load_data


def test_dataset_loads_with_expected_columns(raw_df):
    assert isinstance(raw_df, pd.DataFrame)
    assert len(raw_df) > 1000
    for column in ["type", "title", "country", "release_year", "rating", "duration", "listed_in"]:
        assert column in raw_df.columns


def test_target_has_only_movie_and_tv_show(raw_df):
    assert set(raw_df[TARGET].unique()) <= set(CLASS_NAMES)


def test_missing_file_raises_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_data(tmp_path / "does_not_exist.csv")


def test_file_without_target_column_is_rejected(tmp_path):
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"title": ["A"], "rating": ["PG"]}).to_csv(bad, index=False)
    with pytest.raises(ValueError):
        load_data(bad)

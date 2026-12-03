"""
preprocessing.py
================
Data loading, cleaning and feature engineering for the Content Type
Prediction project (Movie vs TV Show).

Design rules that prevent leakage
---------------------------------
1. The target column ``type`` is NEVER part of the input features.
2. ``show_id`` (an identifier) is never used as a feature.
3. ``duration`` ("90 min" vs "2 Seasons") reveals the answer directly, so it is
   excluded from the production model. It is only used in a clearly labelled
   "leakage demonstration" experiment.
4. Words that reveal the type inside genre names ("TV", "Movies", "Shows",
   "Series") are stripped, so "Horror Movies" and "TV Horror" both become
   "Horror".
5. Everything that must be *learned from data* (imputation values, scaling,
   one-hot categories, vocabularies) lives inside a scikit-learn Pipeline, so
   it is fitted on the training split only.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# --------------------------------------------------------------------------
# Project constants
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "model"
DATASET_CANDIDATES = ["netflix_titles.csv", "Dataset.csv", "netflix.csv"]
DEFAULT_DATA_PATH = DATA_DIR / DATASET_CANDIDATES[0]

TARGET = "type"
ID_COLUMN = "show_id"
CLASS_NAMES = ["Movie", "TV Show"]
POSITIVE_CLASS = "TV Show"

# Raw input columns that may be used as features (target and id excluded).
RAW_FEATURE_COLUMNS = [
    "title",
    "director",
    "country",
    "date_added",
    "release_year",
    "rating",
    "duration",
    "listed_in",
]

# Strings that really mean "value is missing".
MISSING_TOKENS = {"", "nan", "none", "null", "n/a", "na", "not given", "unknown"}

_TYPE_WORDS = re.compile(r"\b(TV|Movies|Movie|Shows|Show|Series)\b", flags=re.IGNORECASE)


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def find_dataset(path: str | Path | None = None) -> Path:
    """Return the dataset path. If ``path`` is None, look inside ``data/``."""
    if path is not None:
        candidate = Path(path)
        if not candidate.exists():
            raise FileNotFoundError(
                f"Dataset not found: {candidate}. Copy netflix_titles.csv into the "
                f"'data' folder of this project."
            )
        return candidate
    for name in DATASET_CANDIDATES:
        candidate = DATA_DIR / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"No dataset found in {DATA_DIR}. Copy netflix_titles.csv into the 'data' folder."
    )


def load_data(path: str | Path | None = None) -> pd.DataFrame:
    """Load the raw CSV and check that the target column exists."""
    csv_path = find_dataset(path)
    try:
        df = pd.read_csv(csv_path, encoding="utf-8-sig")
    except UnicodeDecodeError:
        df = pd.read_csv(csv_path, encoding="latin-1")
    df.columns = [str(c).strip() for c in df.columns]
    if TARGET not in df.columns:
        raise ValueError(f"The dataset must contain a '{TARGET}' column (target variable).")
    if df.empty:
        raise ValueError("The dataset is empty.")
    return df


# --------------------------------------------------------------------------
# Cleaning
# --------------------------------------------------------------------------
def _is_text_column(series: pd.Series) -> bool:
    return pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)


def _normalise_missing(series: pd.Series) -> pd.Series:
    """Strip whitespace and convert placeholder strings to real missing values."""

    def fix(value):
        if pd.isna(value):
            return np.nan
        text = str(value).strip()
        return np.nan if text.lower() in MISSING_TOKENS else text

    return series.astype(object).map(fix)


def missing_value_report(df: pd.DataFrame) -> pd.DataFrame:
    """Count literal NaNs and hidden placeholders ("Not Given", blanks) per column."""
    rows = []
    for col in df.columns:
        literal = int(df[col].isna().sum())
        if _is_text_column(df[col]):
            total = int(_normalise_missing(df[col]).isna().sum())
        else:
            total = literal
        rows.append(
            {
                "column": col,
                "literal_missing": literal,
                "placeholder_missing": total - literal,
                "total_missing": total,
                "percent_missing": round(100.0 * total / max(len(df), 1), 2),
            }
        )
    return pd.DataFrame(rows)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Structural cleaning (no statistics are learned here, so it is leakage-free):
    * strip whitespace, turn placeholders such as "Not Given" into NaN
    * keep only rows whose target is Movie or TV Show
    * drop duplicate rows / duplicate show_id
    * repair rows where a duration was typed into the rating column
    """
    if TARGET not in df.columns:
        raise ValueError(f"Missing target column '{TARGET}'.")
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]

    for col in out.columns:
        if _is_text_column(out[col]):
            out[col] = _normalise_missing(out[col])

    canonical = {name.lower(): name for name in CLASS_NAMES}
    out[TARGET] = out[TARGET].astype(object).map(
        lambda v: canonical.get(str(v).strip().lower()) if not pd.isna(v) else np.nan
    )
    out = out.dropna(subset=[TARGET])

    if ID_COLUMN in out.columns:
        out = out.drop_duplicates(subset=ID_COLUMN)
    out = out.drop_duplicates()

    if "release_year" in out.columns:
        out["release_year"] = pd.to_numeric(out["release_year"], errors="coerce")

    if "rating" in out.columns and "duration" in out.columns:
        bad = out["rating"].astype("string").str.match(r"^\d+\s*(min|season)", case=False, na=False)
        bad = bad.to_numpy(dtype=bool)
        if bad.any():
            out.loc[bad, "duration"] = out.loc[bad, "duration"].fillna(out.loc[bad, "rating"])
            out.loc[bad, "rating"] = np.nan

    return out.reset_index(drop=True)


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return (X, y). X never contains the target or the id column."""
    columns = [c for c in RAW_FEATURE_COLUMNS if c in df.columns]
    X = df[columns].copy()
    y = df[TARGET].copy()
    assert TARGET not in X.columns, "Target leakage: 'type' must not be an input feature."
    assert ID_COLUMN not in X.columns, "show_id must not be an input feature."
    return X, y


# --------------------------------------------------------------------------
# Feature engineering (stateless - safe to apply before the train/test split)
# --------------------------------------------------------------------------
def normalize_genre(genre: str) -> str:
    """Remove type-revealing words: 'Horror Movies' and 'TV Horror' -> 'Horror'."""
    text = _TYPE_WORDS.sub("", str(genre))
    text = re.sub(r"\s+", " ", text).strip(" '\t")
    return text


def _split_list(value) -> list[str]:
    if pd.isna(value):
        return []
    return [part.strip() for part in str(value).split(",") if part.strip()]


def _unique(items: Iterable[str]) -> list[str]:
    seen, result = set(), []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            result.append(item)
    return result


def split_pipe(text) -> list[str]:
    """Tokenizer for the multi-value text columns (tokens are joined by '|')."""
    return [token for token in str(text).split("|") if token]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Turn raw metadata into model features. Works on the cleaned dataset AND on a
    single row typed by a user; any missing raw column is treated as missing.
    """
    data = df.copy()
    for col in RAW_FEATURE_COLUMNS:
        if col not in data.columns:
            data[col] = np.nan

    feats = pd.DataFrame(index=data.index)

    # --- numeric features -------------------------------------------------
    feats["release_year"] = pd.to_numeric(data["release_year"], errors="coerce").astype(float)

    dates = pd.to_datetime(
        data["date_added"].astype("string").str.strip(), errors="coerce", format="mixed"
    )
    feats["year_added"] = dates.dt.year.astype(float)
    feats["month_added"] = dates.dt.month.astype(float)
    feats["added_gap"] = feats["year_added"] - feats["release_year"]

    directors = data["director"].map(_split_list)
    feats["n_directors"] = directors.map(len).astype(float)
    feats["has_director"] = (feats["n_directors"] > 0).astype(float)

    title = data["title"]
    feats["title_n_chars"] = pd.to_numeric(
        title.map(lambda t: np.nan if pd.isna(t) else len(str(t).strip())), errors="coerce"
    ).astype(float)
    feats["title_n_words"] = pd.to_numeric(
        title.map(lambda t: np.nan if pd.isna(t) else len(str(t).split())), errors="coerce"
    ).astype(float)

    # --- multi-value text features ---------------------------------------
    countries = data["country"].map(_split_list).map(_unique)
    feats["n_countries"] = countries.map(len).astype(float)
    feats["countries_text"] = countries.map(lambda items: "|".join(items))

    genres = data["listed_in"].map(_split_list).map(
        lambda items: _unique(normalize_genre(g) for g in items)
    )
    feats["n_genres"] = genres.map(len).astype(float)
    feats["genres_text"] = genres.map(lambda items: "|".join(items))

    # --- categorical -------------------------------------------------------
    feats["rating"] = data["rating"].map(lambda v: np.nan if pd.isna(v) else str(v).strip())
    feats["rating"] = feats["rating"].astype(object)

    # --- duration (ONLY used by the leakage demonstration) ---------------
    duration_text = data["duration"].astype("string").str.strip()
    feats["duration_value"] = pd.to_numeric(
        duration_text.str.extract(r"(\d+)")[0], errors="coerce"
    ).astype(float)
    is_minutes = duration_text.str.contains("min", case=False, na=False).astype(float)
    feats["duration_is_minutes"] = is_minutes.where(duration_text.notna(), np.nan)

    return feats


# --------------------------------------------------------------------------
# Scikit-learn preprocessing
# --------------------------------------------------------------------------
NUMERIC_BASE = [
    "release_year",
    "year_added",
    "month_added",
    "added_gap",
    "n_directors",
    "has_director",
    "title_n_chars",
    "title_n_words",
    "n_countries",
    "n_genres",
]

FEATURE_SCENARIOS = {
    "primary": {
        "label": "Production model (no duration, type words removed from genres)",
        "numeric": NUMERIC_BASE,
        "categorical": ["rating"],
        "text": ["genres_text", "countries_text"],
    },
    "no_genre": {
        "label": "Without genre information",
        "numeric": [c for c in NUMERIC_BASE if c != "n_genres"],
        "categorical": ["rating"],
        "text": ["countries_text"],
    },
    "with_duration": {
        "label": "LEAKAGE DEMO: primary features + duration",
        "numeric": NUMERIC_BASE + ["duration_value", "duration_is_minutes"],
        "categorical": ["rating"],
        "text": ["genres_text", "countries_text"],
    },
}


def build_preprocessor(scenario: str = "primary") -> ColumnTransformer:
    """ColumnTransformer: impute + scale numbers, impute + one-hot ratings, bag-of-tokens text."""
    if scenario not in FEATURE_SCENARIOS:
        raise ValueError(f"Unknown scenario '{scenario}'. Choose from {list(FEATURE_SCENARIOS)}.")
    spec = FEATURE_SCENARIOS[scenario]

    transformers = [
        (
            "num",
            Pipeline(
                [
                    ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                    ("scale", StandardScaler()),
                ]
            ),
            spec["numeric"],
        ),
        (
            "cat",
            Pipeline(
                [
                    ("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=5)),
                ]
            ),
            spec["categorical"],
        ),
    ]
    for column in spec["text"]:
        transformers.append(
            (
                f"txt_{column}",
                CountVectorizer(
                    tokenizer=split_pipe,
                    token_pattern=None,
                    lowercase=False,
                    binary=True,
                    min_df=3 if column == "countries_text" else 1,
                ),
                column,
            )
        )
    return ColumnTransformer(transformers, remainder="drop")


def make_pipeline(model, scenario: str = "primary") -> Pipeline:
    """Full pipeline: raw columns -> engineered features -> preprocessing -> classifier."""
    return Pipeline(
        [
            ("engineer", FunctionTransformer(engineer_features, validate=False)),
            ("preprocess", build_preprocessor(scenario)),
            ("model", model),
        ]
    )


# --------------------------------------------------------------------------
# Helpers used by the dashboard and the metrics file
# --------------------------------------------------------------------------
def explode_genres(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (title, normalised genre) with the content type attached."""
    rows = []
    for content_type, raw in zip(df[TARGET], df["listed_in"]):
        for genre in _unique(normalize_genre(g) for g in _split_list(raw)):
            rows.append((content_type, genre))
    return pd.DataFrame(rows, columns=[TARGET, "genre"])


def explode_countries(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (title, country) with the content type attached."""
    rows = []
    for content_type, raw in zip(df[TARGET], df["country"]):
        for country in _unique(_split_list(raw)):
            rows.append((content_type, country))
    return pd.DataFrame(rows, columns=[TARGET, "country"])


def get_ui_options(df: pd.DataFrame, max_countries: int = 60) -> dict:
    """Choices shown in the prediction form (taken from the real dataset)."""
    genres = explode_genres(df)["genre"].value_counts()
    countries = explode_countries(df)["country"].value_counts().head(max_countries)
    ratings = df["rating"].dropna().value_counts()
    years = df["release_year"].dropna()
    return {
        "ratings": [str(r) for r in ratings.index],
        "countries": [str(c) for c in countries.index],
        "genres": [str(g) for g in genres.index],
        "year_min": int(years.min()),
        "year_max": int(years.max()),
    }


def dataset_summary(raw_df: pd.DataFrame, clean_df: pd.DataFrame) -> dict:
    """Headline statistics of the dataset (all computed, nothing hard-coded)."""
    counts = clean_df[TARGET].value_counts()
    return {
        "rows_raw": int(len(raw_df)),
        "rows_clean": int(len(clean_df)),
        "columns": [str(c) for c in raw_df.columns],
        "n_columns": int(raw_df.shape[1]),
        "class_counts": {str(k): int(v) for k, v in counts.items()},
        "year_min": int(clean_df["release_year"].min()),
        "year_max": int(clean_df["release_year"].max()),
        "n_countries": int(explode_countries(clean_df)["country"].nunique()),
        "n_genres": int(explode_genres(clean_df)["genre"].nunique()),
        "missing_report": missing_value_report(raw_df).to_dict(orient="records"),
    }

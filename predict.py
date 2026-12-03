"""
predict.py
==========
Load the saved pipeline and predict whether a title is a Movie or a TV Show
from its metadata.

Python usage:
    from predict import predict_content_type
    result = predict_content_type({
        "title": "Money Heist",
        "country": "Spain",
        "release_year": 2017,
        "date_added": "2019-12-01",
        "rating": "TV-MA",
        "genres": ["Crime", "Dramas", "International"],
    })
    print(result["prediction"], result["confidence"])

Command line usage:
    python predict.py --title "Money Heist" --country Spain --year 2017 \
        --date-added 2019-12-01 --rating TV-MA --genres "Crime, Dramas, International"

Note: ``duration`` is deliberately NOT an input. "90 min" vs "2 Seasons" gives the
answer away (target leakage), so the production model never sees it.
"""

from __future__ import annotations

import argparse
from datetime import date, datetime
from pathlib import Path
from typing import Mapping

import joblib
import pandas as pd

from preprocessing import DEFAULT_MODEL_DIR, RAW_FEATURE_COLUMNS

MODEL_FILENAME = "best_model.joblib"
CONFIDENCE_NOTE = (
    "Confidence is the model's predicted probability for the chosen class. "
    "It is an estimate learned from the training data, not a guarantee."
)


def load_model(model_dir: str | Path | None = None):
    """Load the saved scikit-learn pipeline (preprocessing + classifier)."""
    path = Path(model_dir or DEFAULT_MODEL_DIR) / MODEL_FILENAME
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {path}. Run 'python train_model.py' first."
        )
    return joblib.load(path)


def _as_text_list(value, name: str) -> str:
    """Accept 'A, B' or ['A', 'B'] and return 'A, B' (empty string if nothing given)."""
    if value is None:
        return ""
    if isinstance(value, str):
        return ", ".join(p.strip() for p in value.split(",") if p.strip())
    if isinstance(value, (list, tuple, set)):
        return ", ".join(str(p).strip() for p in value if str(p).strip())
    raise ValueError(f"'{name}' must be text or a list of text values.")


def build_input_frame(features: Mapping) -> pd.DataFrame:
    """Validate user input and return a one-row DataFrame with the raw columns."""
    if not isinstance(features, Mapping):
        raise ValueError("Input must be a dictionary of metadata fields.")

    release_year = features.get("release_year")
    if release_year in ("", None):
        release_year = None
    else:
        try:
            release_year = int(release_year)
        except (TypeError, ValueError):
            raise ValueError("'release_year' must be a whole number such as 2019.") from None
        if not 1888 <= release_year <= date.today().year + 5:
            raise ValueError("'release_year' is outside a realistic range (1888 - future).")

    date_added = features.get("date_added")
    if isinstance(date_added, (date, datetime)):
        date_added = date_added.isoformat()
    elif date_added in ("", None):
        date_added = None
    else:
        date_added = str(date_added)
        if pd.isna(pd.to_datetime(date_added, errors="coerce", format="mixed")):
            raise ValueError("'date_added' is not a valid date. Use a format like 2020-01-31.")

    rating = features.get("rating")
    rating = None if rating in ("", None) else str(rating).strip()

    row = {
        "title": (str(features["title"]).strip() or None) if features.get("title") else None,
        "director": _as_text_list(features.get("director"), "director") or None,
        "country": _as_text_list(features.get("country"), "country") or None,
        "date_added": date_added,
        "release_year": release_year,
        "rating": rating,
        "duration": None,  # never used by the production model (leakage)
        "listed_in": _as_text_list(
            features.get("genres", features.get("listed_in")), "genres"
        )
        or None,
    }
    informative = [k for k in row if k != "duration" and row[k] is not None]
    if not informative:
        raise ValueError("Please provide at least one metadata field (for example genres or rating).")
    return pd.DataFrame([row], columns=RAW_FEATURE_COLUMNS)


def predict_content_type(features: Mapping, model=None, model_dir: str | Path | None = None) -> dict:
    """
    Predict Movie or TV Show for one title.

    Returns a dictionary with:
        prediction     - "Movie" or "TV Show"
        confidence     - model probability of the predicted class (0-1)
        probabilities  - {"Movie": p, "TV Show": p}
        note           - reminder of what the probability means
    """
    pipeline = model if model is not None else load_model(model_dir)
    frame = build_input_frame(features)
    probabilities = pipeline.predict_proba(frame)[0]
    classes = [str(c) for c in pipeline.classes_]
    best = int(probabilities.argmax())
    return {
        "prediction": classes[best],
        "confidence": float(probabilities[best]),
        "probabilities": {c: float(p) for c, p in zip(classes, probabilities)},
        "note": CONFIDENCE_NOTE,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict whether a Netflix title is a Movie or TV Show.")
    parser.add_argument("--title")
    parser.add_argument("--director")
    parser.add_argument("--country", help="One or more countries, comma-separated")
    parser.add_argument("--year", type=int, help="Release year")
    parser.add_argument("--date-added", help="Date added to Netflix, e.g. 2020-01-31")
    parser.add_argument("--rating", help="Maturity rating, e.g. TV-MA")
    parser.add_argument("--genres", help="Genres, comma-separated, e.g. 'Dramas, International'")
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    args = parser.parse_args()

    result = predict_content_type(
        {
            "title": args.title,
            "director": args.director,
            "country": args.country,
            "release_year": args.year,
            "date_added": args.date_added,
            "rating": args.rating,
            "genres": args.genres,
        },
        model_dir=args.model_dir,
    )
    print(f"Prediction : {result['prediction']}")
    print(f"Confidence : {result['confidence'] * 100:.1f}% (model probability)")
    for label, prob in result["probabilities"].items():
        print(f"  P({label}) = {prob:.4f}")
    print(result["note"])


if __name__ == "__main__":
    main()

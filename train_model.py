"""
train_model.py
==============
Trains and compares four classifiers that predict whether a Netflix title is a
Movie or a TV Show, saves the best pipeline and writes every metric to
model/metrics.json. All numbers come from the real held-out test set.

Usage (from the project folder):
    python train_model.py
    python train_model.py --data data/netflix_titles.csv --seed 42
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier

from preprocessing import (
    CLASS_NAMES,
    DEFAULT_MODEL_DIR,
    FEATURE_SCENARIOS,
    POSITIVE_CLASS,
    PROJECT_ROOT,
    clean_data,
    dataset_summary,
    get_ui_options,
    load_data,
    make_pipeline,
    split_features_target,
)

RANDOM_STATE = 42
MODEL_FILENAME = "best_model.joblib"
METRICS_FILENAME = "metrics.json"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"


def get_models(fast: bool = False, seed: int = RANDOM_STATE) -> dict:
    """The four classifiers. ``fast=True`` uses fewer trees (used by the tests)."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=3000, class_weight="balanced", random_state=seed
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=12, min_samples_leaf=3, class_weight="balanced", random_state=seed
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=60 if fast else 300,
            class_weight="balanced",
            n_jobs=-1,
            random_state=seed,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=60 if fast else 200,
            learning_rate=0.1,
            max_depth=3,
            random_state=seed,
        ),
    }


def evaluate(pipeline, X_test, y_test) -> dict:
    """Compute every metric from the real test predictions."""
    predictions = pipeline.predict(X_test)
    matrix = confusion_matrix(y_test, predictions, labels=CLASS_NAMES)
    report = classification_report(
        y_test, predictions, labels=CLASS_NAMES, output_dict=True, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(
            precision_score(y_test, predictions, pos_label=POSITIVE_CLASS, zero_division=0)
        ),
        "recall": float(recall_score(y_test, predictions, pos_label=POSITIVE_CLASS, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, pos_label=POSITIVE_CLASS, zero_division=0)),
        "f1_macro": float(f1_score(y_test, predictions, average="macro", zero_division=0)),
        "confusion_matrix": matrix.tolist(),
        "classification_report": report,
    }


def top_features(pipeline, n: int = 15) -> list[dict]:
    """Most influential features of a fitted pipeline (importance or |coefficient|)."""
    try:
        names = pipeline.named_steps["preprocess"].get_feature_names_out()
        model = pipeline.named_steps["model"]
        if hasattr(model, "feature_importances_"):
            scores = np.asarray(model.feature_importances_, dtype=float)
            kind = "importance"
        elif hasattr(model, "coef_"):
            scores = np.abs(np.asarray(model.coef_).ravel())
            kind = "|coefficient|"
        else:
            return []
        order = np.argsort(scores)[::-1][:n]
        cleaned = []
        for i in order:
            label = str(names[i]).replace("txt_genres_text__", "genre: ")
            label = label.replace("txt_countries_text__", "country: ")
            label = label.replace("num__", "").replace("cat__rating_", "rating: ")
            cleaned.append({"feature": label, "score": float(scores[i]), "kind": kind})
        return cleaned
    except Exception:  # feature names are a nice-to-have, never a reason to fail
        return []


def save_figures(metrics: dict, reports_dir: Path) -> None:
    """Save static PNG charts for the written report (optional; needs matplotlib)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    figures = reports_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    red, grey = "#E50914", "#8c8c8c"

    names = list(metrics["models"].keys())
    keys = ["accuracy", "precision", "recall", "f1"]
    width = 0.2
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, key in enumerate(keys):
        values = [metrics["models"][n][key] for n in names]
        ax.bar(np.arange(len(names)) + i * width, values, width, label=key.capitalize())
    ax.set_xticks(np.arange(len(names)) + 1.5 * width)
    ax.set_xticklabels(names)
    ax.set_ylim(0.8, 1.0)
    ax.set_ylabel("Score (test set)")
    ax.set_title("Model comparison (TV Show = positive class)")
    ax.legend(ncol=4, loc="lower center")
    fig.tight_layout()
    fig.savefig(figures / "model_comparison.png", dpi=150)
    plt.close(fig)

    best = metrics["best_model"]
    matrix = np.array(metrics["models"][best]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(matrix, cmap="Reds")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(CLASS_NAMES)
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion matrix - {best}")
    for (r, c), value in np.ndenumerate(matrix):
        ax.text(c, r, str(value), ha="center", va="center",
                color="white" if value > matrix.max() / 2 else "black", fontsize=14)
    fig.tight_layout()
    fig.savefig(figures / "confusion_matrix_best.png", dpi=150)
    plt.close(fig)

    counts = metrics["dataset"]["class_counts"]
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.bar(list(counts.keys()), list(counts.values()), color=[red, grey])
    ax.set_title("Class distribution")
    ax.set_ylabel("Titles")
    fig.tight_layout()
    fig.savefig(figures / "class_distribution.png", dpi=150)
    plt.close(fig)


def run_training(
    data_path: str | Path | None = None,
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    reports_dir: str | Path = DEFAULT_REPORTS_DIR,
    test_size: float = 0.2,
    seed: int = RANDOM_STATE,
    cv_folds: int = 5,
    fast: bool = False,
    verbose: bool = True,
) -> dict:
    """Full training workflow. Returns the metrics dictionary that is also saved to disk."""
    log = print if verbose else (lambda *a, **k: None)
    model_dir, reports_dir = Path(model_dir), Path(reports_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1-3. Load, inspect, clean --------------------------------------------
    raw = load_data(data_path)
    clean = clean_data(raw)
    log(f"Loaded {len(raw)} rows x {raw.shape[1]} columns; {len(clean)} rows after cleaning.")
    log(f"Class counts: {clean['type'].value_counts().to_dict()}")

    # 6-8. Target, leakage guard, stratified split -------------------------
    X, y = split_features_target(clean)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )
    log(f"Train: {len(X_train)} rows | Test: {len(X_test)} rows (stratified split)")

    metrics: dict = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "random_state": seed,
        "test_size": test_size,
        "cv_folds": cv_folds,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "class_names": CLASS_NAMES,
        "positive_class": POSITIVE_CLASS,
        "feature_columns_used": list(X.columns),
        "dataset": dataset_summary(raw, clean),
        "ui_options": get_ui_options(clean),
        "models": {},
    }

    # 9-10. Train and compare the four models (primary feature set) --------
    scorer = make_scorer(f1_score, pos_label=POSITIVE_CLASS)
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    fitted = {}
    for name, model in get_models(fast, seed).items():
        pipe = make_pipeline(model, "primary")
        start = time.time()
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring=scorer)
        pipe.fit(X_train, y_train)
        seconds = time.time() - start
        result = evaluate(pipe, X_test, y_test)
        result.update(
            {
                "cv_f1_mean": float(cv_scores.mean()),
                "cv_f1_std": float(cv_scores.std()),
                "train_seconds": round(seconds, 1),
            }
        )
        metrics["models"][name] = result
        fitted[name] = pipe
        log(
            f"  {name:<20} CV-F1 {result['cv_f1_mean']:.4f} | test acc {result['accuracy']:.4f} "
            f"| P {result['precision']:.4f} | R {result['recall']:.4f} | F1 {result['f1']:.4f}"
        )

    # 11. Select the best model with cross-validation on TRAINING data only -
    best_name = max(metrics["models"], key=lambda n: metrics["models"][n]["cv_f1_mean"])
    metrics["best_model"] = best_name
    metrics["selection_metric"] = (
        f"Highest mean {cv_folds}-fold cross-validated F1-score of the '{POSITIVE_CLASS}' class "
        "on the training split (the test set is not used for selection)."
    )
    metrics["top_features"] = top_features(fitted[best_name])
    log(f"Best model: {best_name}")

    # Feature-set ablation, including the deliberate leakage demonstration --
    metrics["ablation"] = {}
    for scenario, spec in FEATURE_SCENARIOS.items():
        metrics["ablation"][scenario] = {"label": spec["label"], "models": {}}
        for name, model in get_models(fast, seed).items():
            if scenario == "primary":
                res = metrics["models"][name]
            else:
                pipe = make_pipeline(model, scenario).fit(X_train, y_train)
                res = evaluate(pipe, X_test, y_test)
            metrics["ablation"][scenario]["models"][name] = {
                k: res[k] for k in ("accuracy", "precision", "recall", "f1", "f1_macro")
            }
        log(f"  Ablation done: {scenario}")

    # 12. Save the model and the metrics ---------------------------------
    joblib.dump(fitted[best_name], model_dir / MODEL_FILENAME, compress=3)
    with open(model_dir / METRICS_FILENAME, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    save_figures(metrics, reports_dir)
    log(f"Saved model -> {model_dir / MODEL_FILENAME}")
    log(f"Saved metrics -> {model_dir / METRICS_FILENAME}")
    return metrics


def print_summary(metrics: dict) -> None:
    """Readable console summary (ASCII only so it works in any Windows terminal)."""
    print("\n" + "=" * 78)
    print(f"{'Model':<22}{'Accuracy':>10}{'Precision':>11}{'Recall':>9}{'F1':>9}{'CV-F1':>9}")
    print("-" * 78)
    for name, m in metrics["models"].items():
        print(
            f"{name:<22}{m['accuracy']:>10.4f}{m['precision']:>11.4f}"
            f"{m['recall']:>9.4f}{m['f1']:>9.4f}{m['cv_f1_mean']:>9.4f}"
        )
    print("=" * 78)
    best = metrics["best_model"]
    print(f"Best model (by cross-validated F1): {best}")
    print("Confusion matrix (rows = actual, cols = predicted; order: Movie, TV Show):")
    for row in metrics["models"][best]["confusion_matrix"]:
        print("   ", row)
    print("\nClassification report:")
    report = metrics["models"][best]["classification_report"]
    print(f"{'':<14}{'precision':>10}{'recall':>9}{'f1-score':>10}{'support':>9}")
    for label in CLASS_NAMES + ["macro avg", "weighted avg"]:
        r = report[label]
        print(
            f"{label:<14}{r['precision']:>10.4f}{r['recall']:>9.4f}"
            f"{r['f1-score']:>10.4f}{int(r['support']):>9}"
        )
    print(f"{'accuracy':<14}{'':>10}{'':>9}{report['accuracy']:>10.4f}{int(report['macro avg']['support']):>9}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Movie vs TV Show classifier.")
    parser.add_argument("--data", default=None, help="Path to netflix_titles.csv (default: data/)")
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--reports-dir", default=str(DEFAULT_REPORTS_DIR))
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--fast", action="store_true", help="Fewer trees (quick smoke run)")
    args = parser.parse_args()

    metrics = run_training(
        data_path=args.data,
        model_dir=args.model_dir,
        reports_dir=args.reports_dir,
        test_size=args.test_size,
        seed=args.seed,
        cv_folds=args.cv_folds,
        fast=args.fast,
    )
    print_summary(metrics)


if __name__ == "__main__":
    main()

"""
app.py - Netflix Content Type Prediction dashboard (Streamlit).

Run with:   streamlit run app.py
"""

from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from predict import load_model, predict_content_type
from preprocessing import (
    CLASS_NAMES,
    DEFAULT_MODEL_DIR,
    clean_data,
    explode_countries,
    explode_genres,
    find_dataset,
    load_data,
    missing_value_report,
)

NETFLIX_RED = "#E50914"
LIGHT_GREY = "#B3B3B3"
COLOR_MAP = {"Movie": NETFLIX_RED, "TV Show": LIGHT_GREY}
PAGES = ["Home", "Prediction", "Model Performance", "Dataset Insights", "How It Works"]

st.set_page_config(
    page_title="Content Type Prediction",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS = """
<style>
.stApp { background-color: #141414; }
h1, h2, h3 { color: #f5f5f1; letter-spacing: 0.2px; }
.hero-title { font-size: 2.4rem; font-weight: 800; color: #E50914; margin-bottom: 0; }
.hero-sub { color: #b3b3b3; font-size: 1.05rem; margin-top: 0.2rem; }
.card { background: #1f1f1f; border: 1px solid #2d2d2d; border-left: 4px solid #E50914;
        border-radius: 8px; padding: 14px 18px; margin-bottom: 10px; }
.card h4 { margin: 0 0 6px 0; color: #f5f5f1; }
.card p { margin: 0; color: #cfcfcf; font-size: 0.95rem; }
.result-card { background: #1f1f1f; border: 1px solid #E50914; border-radius: 12px;
               padding: 22px; text-align: center; }
.result-label { color: #b3b3b3; font-size: 0.9rem; text-transform: uppercase; letter-spacing: 1px; }
.result-value { font-size: 2.6rem; font-weight: 800; color: #E50914; }
.small-note { color: #9a9a9a; font-size: 0.85rem; }
[data-testid="stMetric"] { background: #1f1f1f; border: 1px solid #2d2d2d; border-radius: 8px; padding: 12px 16px; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Cached loaders
# --------------------------------------------------------------------------
def _model_dir() -> Path:
    return Path(os.environ.get("CTP_MODEL_DIR", DEFAULT_MODEL_DIR))


@st.cache_data(show_spinner=False)
def load_clean_data(path_text: str | None):
    raw = load_data(path_text)
    return raw, clean_data(raw)


@st.cache_data(show_spinner=False)
def load_metrics(model_dir_text: str):
    with open(Path(model_dir_text) / "metrics.json", encoding="utf-8") as handle:
        return json.load(handle)


@st.cache_resource(show_spinner=False)
def get_model(model_dir_text: str):
    return load_model(model_dir_text)


def style_figure(fig, height: int = 380):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#f5f5f1",
        margin=dict(l=10, r=10, t=50, b=10),
        legend_title_text="",
    )
    fig.update_xaxes(gridcolor="#2d2d2d")
    fig.update_yaxes(gridcolor="#2d2d2d")
    return fig


def card(title: str, body: str) -> None:
    st.markdown(f'<div class="card"><h4>{title}</h4><p>{body}</p></div>', unsafe_allow_html=True)


def pct(value: float) -> str:
    return f"{value * 100:.2f}%"


# --------------------------------------------------------------------------
# Load everything once (with friendly errors)
# --------------------------------------------------------------------------
data_path = os.environ.get("CTP_DATA_PATH")
try:
    find_dataset(data_path)
    raw_df, df = load_clean_data(data_path)
except FileNotFoundError as error:
    st.error(f"Dataset problem: {error}")
    st.stop()

model_dir_text = str(_model_dir())
if not (Path(model_dir_text) / "metrics.json").exists() or not (
    Path(model_dir_text) / "best_model.joblib"
).exists():
    st.error("The trained model was not found. Open a terminal in the project folder and run:")
    st.code("python train_model.py", language="bash")
    st.stop()

metrics = load_metrics(model_dir_text)
model = get_model(model_dir_text)
options = metrics["ui_options"]
best_name = metrics["best_model"]
best_metrics = metrics["models"][best_name]


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="hero-title" style="font-size:1.6rem;">NETFLIX</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Content Type Prediction</div>', unsafe_allow_html=True)
    st.write("")
    page = st.radio("Navigate", PAGES, key="page", label_visibility="collapsed")
    st.divider()
    st.caption("Best model")
    st.markdown(f"**{best_name}**")
    st.caption(f"Test accuracy: {pct(best_metrics['accuracy'])}")
    st.caption("Auspify Technologies - ML Internship Project 2")


# --------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------
def page_home() -> None:
    st.markdown('<div class="hero-title">Content Type Prediction</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-sub">Can a machine learning model tell whether a Netflix title is a '
        "<b>Movie</b> or a <b>TV Show</b> using only its metadata?</div>",
        unsafe_allow_html=True,
    )
    st.write("")
    st.write(
        "This project trains and compares four classification models on the Netflix Movies and "
        "TV Shows dataset. It uses release year, date added, rating, country, genres, director "
        "information and title features. The title's duration is deliberately excluded, because "
        "'90 min' versus '2 Seasons' would reveal the answer (target leakage)."
    )

    counts = df["type"].value_counts()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total titles", f"{len(df):,}")
    c2.metric("Movies", f"{counts.get('Movie', 0):,}", f"{counts.get('Movie', 0) / len(df) * 100:.1f}%", delta_color="off")
    c3.metric("TV Shows", f"{counts.get('TV Show', 0):,}", f"{counts.get('TV Show', 0) / len(df) * 100:.1f}%", delta_color="off")
    c4.metric("Best model accuracy", pct(best_metrics["accuracy"]))

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Columns in dataset", metrics["dataset"]["n_columns"])
    c6.metric("Release years", f"{metrics['dataset']['year_min']} - {metrics['dataset']['year_max']}")
    c7.metric("Countries", metrics["dataset"]["n_countries"])
    c8.metric("Distinct genres", metrics["dataset"]["n_genres"])

    left, right = st.columns([1, 1])
    with left:
        fig = px.pie(
            names=counts.index,
            values=counts.values,
            hole=0.55,
            color=counts.index,
            color_discrete_map=COLOR_MAP,
            title="Movie vs TV Show distribution",
        )
        fig.update_traces(textinfo="percent+label")
        st.plotly_chart(style_figure(fig), use_container_width=True)
    with right:
        st.subheader("Missing values in the raw file")
        report = missing_value_report(raw_df)
        report = report[report["total_missing"] > 0].rename(
            columns={
                "column": "Column",
                "literal_missing": "Blank cells",
                "placeholder_missing": "Placeholders (e.g. 'Not Given')",
                "total_missing": "Total missing",
                "percent_missing": "% missing",
            }
        )
        if report.empty:
            st.success("No missing values found.")
        else:
            st.dataframe(report, hide_index=True, use_container_width=True)
        st.markdown(
            '<div class="small-note">Placeholders are converted to real missing values and then '
            "imputed inside the training pipeline.</div>",
            unsafe_allow_html=True,
        )

    st.subheader("Sample of the dataset")
    st.dataframe(df.head(10), hide_index=True, use_container_width=True)


def page_prediction() -> None:
    st.title("Predict the content type")
    st.write("Enter whatever metadata you know. The trained model estimates whether the title is a Movie or a TV Show.")

    with st.form("predict_form"):
        left, right = st.columns(2)
        title = left.text_input("Title (optional)", placeholder="e.g. Money Heist")
        director = left.text_input(
            "Director(s) (optional, comma-separated)",
            placeholder="Leave blank if no director is listed",
        )
        countries = left.multiselect("Country / countries", options["countries"])
        rating = right.selectbox("Maturity rating", ["(unknown)"] + options["ratings"])
        release_year = right.number_input(
            "Release year", min_value=1900, max_value=2030, value=2019, step=1
        )
        date_known = right.checkbox("I know the date it was added to Netflix", value=True)
        date_added = right.date_input(
            "Date added to Netflix",
            value=date(2020, 1, 1),
            min_value=date(2007, 1, 1),
            max_value=date(2030, 12, 31),
        )
        genres = st.multiselect(
            "Genres (type-specific words such as 'TV' or 'Movies' are removed from the names)",
            options["genres"],
        )
        submitted = st.form_submit_button("Predict content type", type="primary")

    st.markdown(
        '<div class="small-note">Duration is not an input on purpose: minutes vs seasons would '
        "give the answer away and make the model meaningless.</div>",
        unsafe_allow_html=True,
    )

    if not submitted:
        return

    features = {
        "title": title,
        "director": director,
        "country": countries,
        "release_year": int(release_year),
        "date_added": date_added if date_known else None,
        "rating": None if rating == "(unknown)" else rating,
        "genres": genres,
    }
    try:
        result = predict_content_type(features, model=model)
    except ValueError as error:
        st.warning(str(error))
        return

    st.write("")
    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown(
            f'<div class="result-card"><div class="result-label">Predicted type</div>'
            f'<div class="result-value">{result["prediction"]}</div>'
            f'<div class="result-label">Model probability: {result["confidence"] * 100:.1f}%</div></div>',
            unsafe_allow_html=True,
        )
    with c2:
        probs = result["probabilities"]
        fig = go.Figure(
            go.Bar(
                x=[probs[c] * 100 for c in CLASS_NAMES],
                y=CLASS_NAMES,
                orientation="h",
                marker_color=[COLOR_MAP[c] for c in CLASS_NAMES],
                text=[f"{probs[c] * 100:.1f}%" for c in CLASS_NAMES],
                textposition="auto",
            )
        )
        fig.update_layout(title="Model probability for each class (%)", xaxis_range=[0, 100])
        st.plotly_chart(style_figure(fig, 220), use_container_width=True)

    st.caption(result["note"])
    if not str(director).strip():
        no_director = df[df["director"].isna()]
        no_director_tv_share = 100.0 * (no_director["type"] == "TV Show").mean() if len(no_director) else 0.0
        st.info(
            f"Heads-up: in this dataset, {no_director_tv_share:.0f}% of titles with no listed director are TV Shows, so "
            "leaving the director blank pushes the model towards 'TV Show'. This is a property of "
            "the data, not a rule of the real world."
        )


def page_performance() -> None:
    st.title("Model performance")
    st.write(
        f"All numbers below were computed on a held-out test set of **{metrics['n_test']:,} titles** "
        f"(stratified 80/20 split, random seed {metrics['random_state']}). "
        f"The positive class for precision, recall and F1 is **{metrics['positive_class']}**."
    )

    rows = []
    for name, m in metrics["models"].items():
        rows.append(
            {
                "Model": name,
                "Accuracy": m["accuracy"],
                "Precision": m["precision"],
                "Recall": m["recall"],
                "F1-score": m["f1"],
                "CV F1 (train)": m["cv_f1_mean"],
            }
        )
    table = pd.DataFrame(rows)

    st.success(f"Selected model: **{best_name}**. {metrics['selection_metric']}")

    long = table.melt(id_vars="Model", value_vars=["Accuracy", "Precision", "Recall", "F1-score"], var_name="Metric", value_name="Score")
    fig = px.bar(long, x="Model", y="Score", color="Metric", barmode="group", title="Model comparison (test set)",
                 color_discrete_sequence=[NETFLIX_RED, "#b3b3b3", "#f5f5f1", "#831010"])
    fig.update_yaxes(range=[max(0.0, long["Score"].min() - 0.02), 1.0])
    st.plotly_chart(style_figure(fig, 420), use_container_width=True)

    st.dataframe(
        table.style.format({c: "{:.4f}" for c in table.columns if c != "Model"}),
        hide_index=True,
        use_container_width=True,
    )

    st.subheader("Confusion matrix and classification report")
    chosen = st.selectbox("Choose a model", list(metrics["models"].keys()), index=list(metrics["models"].keys()).index(best_name), key="cm_model")
    m = metrics["models"][chosen]
    left, right = st.columns(2)
    with left:
        matrix = m["confusion_matrix"]
        fig = px.imshow(
            matrix,
            x=[f"Predicted {c}" for c in CLASS_NAMES],
            y=[f"Actual {c}" for c in CLASS_NAMES],
            text_auto=True,
            color_continuous_scale=["#1f1f1f", NETFLIX_RED],
            title=f"Confusion matrix - {chosen}",
        )
        fig.update_coloraxes(showscale=False)
        st.plotly_chart(style_figure(fig, 360), use_container_width=True)
    with right:
        report = pd.DataFrame(m["classification_report"]).T
        report = report.loc[CLASS_NAMES + ["macro avg", "weighted avg"] + (["accuracy"] if "accuracy" in report.index else [])]
        report["support"] = report["support"].astype(int)
        st.dataframe(report.style.format({"precision": "{:.4f}", "recall": "{:.4f}", "f1-score": "{:.4f}"}), use_container_width=True)
        tn, fp = matrix[0]
        fn, tp = matrix[1]
        st.caption(
            f"Correct: {tn + tp:,} of {tn + tp + fp + fn:,} test titles. "
            f"{fp} Movies were labelled TV Show; {fn} TV Shows were labelled Movie."
        )

    st.subheader("What drives the best model's decisions?")
    top = pd.DataFrame(metrics.get("top_features", []))
    if not top.empty:
        fig = px.bar(top.iloc[::-1], x="score", y="feature", orientation="h", title=f"Top features - {best_name} ({top['kind'].iloc[0]})")
        fig.update_traces(marker_color=NETFLIX_RED)
        st.plotly_chart(style_figure(fig, 430), use_container_width=True)
        st.caption(
            "'has_director' and 'n_directors' dominate because in this dataset most TV Shows have "
            "no director listed. This is a pattern in the data, not a general truth."
        )

    st.subheader("Leakage check: why duration is excluded")
    scenario_rows = []
    for key, info in metrics["ablation"].items():
        for model_name, res in info["models"].items():
            scenario_rows.append({"Feature set": info["label"], "Model": model_name, "Accuracy": res["accuracy"], "F1-score": res["f1"]})
    scenarios = pd.DataFrame(scenario_rows)
    fig = px.bar(scenarios, x="Model", y="Accuracy", color="Feature set", barmode="group", title="Accuracy by feature set",
                 color_discrete_sequence=[NETFLIX_RED, "#b3b3b3", "#f5f5f1"])
    fig.update_yaxes(range=[0.85, 1.005])
    st.plotly_chart(style_figure(fig, 400), use_container_width=True)
    st.caption(
        "With duration added, every model becomes (almost) perfect, because Movies are measured in "
        "minutes and TV Shows in seasons. That is leakage, so the production model does not use it."
    )


def page_insights() -> None:
    st.title("Dataset insights")
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["Content distribution", "Release year", "Ratings", "Genres", "Countries"])

    with tab1:
        counts = df["type"].value_counts().reset_index()
        counts.columns = ["Type", "Titles"]
        c1, c2 = st.columns(2)
        fig = px.bar(counts, x="Type", y="Titles", color="Type", color_discrete_map=COLOR_MAP, text="Titles", title="Titles per type")
        c1.plotly_chart(style_figure(fig), use_container_width=True)
        director_known = df["director"].notna().map({True: "Director listed", False: "No director listed"})
        cross = pd.crosstab(director_known, df["type"]).reset_index().melt(id_vars="director", var_name="Type", value_name="Titles") if "director" in df else None
        if cross is not None:
            cross.columns = ["Director", "Type", "Titles"]
            fig = px.bar(cross, x="Director", y="Titles", color="Type", barmode="group", color_discrete_map=COLOR_MAP, title="Director information by type")
            c2.plotly_chart(style_figure(fig), use_container_width=True)
        st.caption("Titles without a listed director are overwhelmingly TV Shows - a strong pattern the model can learn.")

    with tab2:
        fig = px.histogram(df, x="release_year", color="type", nbins=60, barmode="stack", color_discrete_map=COLOR_MAP, title="Titles by release year")
        st.plotly_chart(style_figure(fig, 400), use_container_width=True)
        added = pd.to_datetime(df["date_added"].astype("string"), errors="coerce", format="mixed").dt.year
        by_year = pd.DataFrame({"Year added": added, "Type": df["type"]}).dropna().groupby(["Year added", "Type"]).size().reset_index(name="Titles")
        fig = px.line(by_year, x="Year added", y="Titles", color="Type", markers=True, color_discrete_map=COLOR_MAP, title="Titles added to Netflix per year")
        st.plotly_chart(style_figure(fig, 380), use_container_width=True)

    with tab3:
        rating_counts = df.assign(rating=df["rating"].fillna("Unknown")).groupby(["rating", "type"]).size().reset_index(name="Titles")
        order = df["rating"].fillna("Unknown").value_counts().index.tolist()
        fig = px.bar(rating_counts, x="rating", y="Titles", color="type", barmode="group", category_orders={"rating": order}, color_discrete_map=COLOR_MAP, title="Rating distribution by type")
        fig.update_xaxes(title="Rating")
        st.plotly_chart(style_figure(fig, 420), use_container_width=True)

    with tab4:
        genre_df = explode_genres(df)
        top = genre_df["genre"].value_counts().head(15).index
        g = genre_df[genre_df["genre"].isin(top)].groupby(["genre", "type"]).size().reset_index(name="Titles")
        fig = px.bar(g, x="Titles", y="genre", color="type", orientation="h", category_orders={"genre": list(top[::-1])}, color_discrete_map=COLOR_MAP, title="Top 15 genres (type words removed)")
        fig.update_yaxes(title="")
        st.plotly_chart(style_figure(fig, 520), use_container_width=True)
        st.caption("Genre names such as 'Horror Movies' and 'TV Horror' are merged into 'Horror' so the model cannot read the answer from the label.")

    with tab5:
        country_df = explode_countries(df)
        top = country_df["country"].value_counts().head(12).index
        c = country_df[country_df["country"].isin(top)].groupby(["country", "type"]).size().reset_index(name="Titles")
        fig = px.bar(c, x="Titles", y="country", color="type", orientation="h", category_orders={"country": list(top[::-1])}, color_discrete_map=COLOR_MAP, title="Top 12 countries")
        fig.update_yaxes(title="")
        st.plotly_chart(style_figure(fig, 480), use_container_width=True)


def page_how_it_works() -> None:
    st.title("How it works")
    st.write("The project follows the standard machine learning workflow. Click each step to see what happens.")

    with st.expander("1. Data preprocessing", expanded=True):
        st.markdown(
            "- Load `netflix_titles.csv` and confirm the target column `type` exists.\n"
            "- Strip whitespace and turn placeholders such as **'Not Given'** and blank strings into real missing values.\n"
            "- Keep only rows labelled Movie or TV Show and remove duplicate rows / duplicate `show_id`.\n"
            "- Missing numbers are filled with the **median**, missing ratings with **'Unknown'**. These values are learned from the training split only, inside a scikit-learn `Pipeline`."
        )
    with st.expander("2. Feature engineering"):
        st.markdown(
            "- **Date features:** year and month the title was added, and the gap between release year and year added.\n"
            "- **Director features:** whether a director is listed and how many.\n"
            "- **Title features:** number of characters and words.\n"
            "- **Genres and countries:** split into separate values and turned into 0/1 columns (bag-of-tokens). Words such as 'TV' and 'Movies' are removed from genre names.\n"
            "- **Rating:** one-hot encoded.\n"
            "- **Excluded on purpose:** `type` (the target), `show_id` (an identifier) and `duration` (it reveals the answer)."
        )
    with st.expander("3. Model training"):
        st.markdown(
            "- A **stratified 80/20 split** keeps the Movie / TV Show ratio equal in training and test sets.\n"
            "- Four models are trained: **Logistic Regression, Decision Tree, Random Forest, Gradient Boosting**.\n"
            "- Each model is wrapped in a `Pipeline` with a `ColumnTransformer`, so preprocessing is fitted on training data only.\n"
            f"- The best model is chosen using **{metrics['cv_folds']}-fold cross-validated F1-score on the training data**; the test set is never used for selection."
        )
    with st.expander("4. Model evaluation"):
        st.markdown(
            "- Accuracy, precision, recall and F1-score are computed on the untouched test set.\n"
            "- The **confusion matrix** shows which errors are made; the **classification report** gives per-class scores.\n"
            "- A **leakage experiment** shows what happens if duration is included (accuracy jumps to 100%), which proves why it is excluded."
        )
    with st.expander("5. Prediction workflow"):
        st.markdown(
            "1. You enter the metadata in the Prediction page.\n"
            "2. The input is validated and turned into a one-row table.\n"
            "3. The saved pipeline applies the same feature engineering and preprocessing used in training.\n"
            "4. The classifier outputs a probability for each class; the larger one becomes the prediction.\n"
            "5. The probability is the model's estimate learned from this dataset, not a guarantee."
        )

    st.subheader("Pipeline at a glance")
    cols = st.columns(5)
    steps = [("Raw CSV", f"{len(raw_df):,} titles"), ("Clean", "placeholders to NaN"), ("Features", "numeric + text"), ("Train", "4 models + CV"), ("Predict", "Movie / TV Show")]
    for col, (head, body) in zip(cols, steps):
        with col:
            card(head, body)


PAGE_FUNCTIONS = {
    "Home": page_home,
    "Prediction": page_prediction,
    "Model Performance": page_performance,
    "Dataset Insights": page_insights,
    "How It Works": page_how_it_works,
}
PAGE_FUNCTIONS[page]()

# Content Type Prediction - Netflix Movie vs TV Show Classifier

**Auspify Technologies - Machine Learning Internship, Project 2**

A complete machine learning classification project that predicts whether a Netflix title is a
**Movie** or a **TV Show** from its metadata, with a Netflix-inspired Streamlit dashboard.
This is a separate project from the Netflix Content Recommendation System (Task 1) and does not
modify it.

## Highlights

- Four models compared: Logistic Regression, Decision Tree, Random Forest, Gradient Boosting
- scikit-learn `Pipeline` + `ColumnTransformer`: preprocessing is fitted on the training split only
- Stratified 80/20 split, 5-fold cross-validation for model selection
- **Target-leakage handling**: `type` and `show_id` are never features, and the `duration` column
  ("90 min" vs "2 Seasons") is excluded because it gives the answer away. A leakage experiment
  proves this with real numbers
- All metrics are computed from the real test set and stored in `model/metrics.json`
- 50 automated tests (data, missing values, preprocessing, training, prediction, Streamlit app)

## Results (actual run, test set of 1,758 titles)

TV Show is the positive class for precision, recall and F1.

| Model | Accuracy | Precision | Recall | F1-score | CV F1 (train) |
|---|---|---|---|---|---|
| Logistic Regression | 0.9835 | 0.9684 | 0.9775 | 0.9729 | 0.9758 |
| Decision Tree | 0.9869 | 0.9793 | 0.9775 | 0.9784 | 0.9760 |
| Random Forest | 0.9869 | 0.9775 | 0.9794 | 0.9784 | 0.9769 |
| **Gradient Boosting (selected)** | **0.9869** | **0.9793** | **0.9775** | **0.9784** | **0.9793** |

Selected model: **Gradient Boosting**, chosen by the highest cross-validated F1 on the training data
(the test set is not used for selection). Its confusion matrix (rows = actual, columns = predicted):

| | Predicted Movie | Predicted TV Show |
|---|---|---|
| **Actual Movie** | 1214 | 11 |
| **Actual TV Show** | 12 | 521 |

**Honest interpretation:** the three best models differ by only one or two test titles, so they
are effectively tied. The selection of Gradient Boosting rests on a small cross-validation margin.
Re-running on a different library version can move a score by one prediction (for example Random
Forest); this is normal.

**Important dataset finding:** in this dataset 93.3% of titles with *no listed director* are TV
Shows (2,415 of 2,588), while 96.0% of titles *with* a director are Movies. The model learns this
pattern (`has_director` and `n_directors` carry about 82.5% of the Gradient Boosting feature
importance). It is a property of how this dataset was collected, not a rule of the real world.

**Leakage experiment** (same split, same models):

| Feature set | Accuracy range over the 4 models |
|---|---|
| Production model (no duration) | 0.9835 - 0.9869 |
| Without genre information | 0.9317 - 0.9494 |
| Production features **plus duration** (leakage) | **1.0000 for every model** |

## Project structure

```
Content_Type_Prediction/
    app.py                 Streamlit dashboard (5 pages)
    train_model.py         Trains, compares and saves the models; writes metrics.json
    predict.py             Load the saved model and predict for new input (Python + CLI)
    preprocessing.py       Loading, cleaning, feature engineering, sklearn pipeline
    requirements.txt       Python dependencies
    pytest.ini             Test configuration
    README.md              This file
    report.md              Full project report
    viva_questions.md      Viva questions and answers
    .streamlit/config.toml Dark Netflix theme
    data/                  netflix_titles.csv (copy of your dataset)
    model/                 best_model.joblib and metrics.json (created by train_model.py)
    reports/figures/       Charts saved from the real training run (PNG)
    notebooks/             Exploration notebook
    screenshots/           Put your app screenshots here
    tests/                 Automated tests
```

## Dataset

File: `netflix_titles.csv` (8,790 rows, 10 columns): `show_id, type, title, director, country,
date_added, release_year, rating, duration, listed_in`. This copy has **no `cast` or `description`
columns**, so they are not used. There are no blank cells, but `director` has 2,588 "Not Given"
placeholders (29.44%), `country` has 287 (3.27%) and `title` has 1. These placeholders are
converted to real missing values and then imputed inside the pipeline.

### How to copy the dataset from your Task 1 project (Windows PowerShell)

Copying only **reads** the original and writes a new file, so Task 1 is not modified.

```powershell
Copy-Item "C:\path\to\Netflix_Recommendation\data\netflix_titles.csv" ".\Content_Type_Prediction\data\netflix_titles.csv"
```

Replace the first path with the real location of your Task 1 file. If your file has a different
name (for example `Dataset.csv`), the code also finds `Dataset.csv` or `netflix.csv` inside `data/`.

## Installation (Windows)

Use Python 3.10, 3.11 or 3.12. Open PowerShell in the folder that contains `Content_Type_Prediction`:

```powershell
cd Content_Type_Prediction
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell blocks the activation script, run this once and try again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

In Command Prompt use `venv\Scripts\activate.bat` instead.

## Run the project

```powershell
python train_model.py        # trains 4 models (about 30-60 seconds), saves model + metrics
python -m pytest             # runs all 50 tests
streamlit run app.py         # opens the dashboard at http://localhost:8501
```

**Important:** run `python train_model.py` on your own machine. The saved `.joblib` file is tied to
the scikit-learn version used to create it, so training locally guarantees it loads correctly. The
metrics in the dashboard are then computed from your own run.

### Predict from the command line

```powershell
python predict.py --title "Money Heist" --country Spain --year 2017 --date-added 2019-12-01 --rating TV-MA --genres "Crime, Dramas, International"
```

### Predict from Python

```python
from predict import predict_content_type

result = predict_content_type({
    "director": "Kirsten Johnson",
    "country": "United States",
    "release_year": 2020,
    "date_added": "2021-09-25",
    "rating": "PG-13",
    "genres": ["Documentaries"],
})
print(result["prediction"], result["confidence"])   # confidence = model probability
```

## Dashboard pages

| Page | Content |
|---|---|
| Home | Introduction, dataset statistics, Movie / TV Show distribution, missing-value table |
| Prediction | Form for the available metadata, predicted type and model probability |
| Model Performance | Comparison chart and table, confusion matrix, classification report, top features, leakage check |
| Dataset Insights | Content distribution, release year, ratings, genres, countries |
| How It Works | Preprocessing, feature engineering, training, evaluation, prediction workflow |

The "confidence" shown on the Prediction page is the model's predicted probability for the chosen
class. It is an estimate learned from this dataset, not a guarantee.

## Methodology in brief

1. **Load and inspect** the CSV, check the columns that really exist.
2. **Clean:** strip text, convert placeholders ("Not Given", blanks) to missing values, keep only
   valid labels, drop duplicates.
3. **Engineer features:** year/month added, gap between release and added year, director flags,
   title length and word count, bag-of-tokens for genres and countries, one-hot rating.
4. **Prevent leakage:** exclude `type`, `show_id` and `duration`; remove "TV", "Movies", "Shows",
   "Series" from genre names (so "Horror Movies" and "TV Horror" both become "Horror").
5. **Split** 80/20 with stratification (random seed 42).
6. **Train** four models inside a `Pipeline` (median imputation, scaling, one-hot encoding and
   vocabularies are learned from training data only).
7. **Select** the best model by 5-fold cross-validated F1 on the training split.
8. **Evaluate** on the untouched test set and **save** the pipeline.

## Tests

`python -m pytest` runs 50 tests covering: dataset loading, missing-value handling, preprocessing
(including leakage guards), model training (metrics are cross-checked against the confusion
matrix), prediction output, saved model loading, and every Streamlit page using Streamlit's
`AppTest`. Tests train a small fast model in a temporary folder, so they never overwrite your real
`model/` files.

## Limitations

- The dataset is a snapshot (titles up to 2021); results may not transfer to newer Netflix content.
- The director-missing pattern inflates how easy the task is (see above).
- Directors' and titles' names are not used as text features; only simple derived features are.
- Prediction probabilities are not calibrated.

## Troubleshooting

| Problem | Fix |
|---|---|
| `Trained model not found` | Run `python train_model.py` first |
| `No dataset found` | Copy `netflix_titles.csv` into the `data` folder |
| Model fails to load after copying to another PC | Run `python train_model.py` again on that PC |
| `streamlit` not recognised | Activate the virtual environment, or use `python -m streamlit run app.py` |
| Port already in use | `streamlit run app.py --server.port 8502` |

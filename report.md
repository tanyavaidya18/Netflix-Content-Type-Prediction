# Content Type Prediction Model

**Project Report - Machine Learning Internship, Project 2**
**Organisation:** Auspify Technologies

---

## 1. Abstract

This project builds a supervised machine learning classifier that predicts whether a Netflix title
is a **Movie** or a **TV Show** using only its metadata. Using a dataset of 8,790 titles, four
classification algorithms (Logistic Regression, Decision Tree, Random Forest and Gradient
Boosting) were trained inside scikit-learn pipelines and compared on a stratified held-out test set
of 1,758 titles. The selected model, Gradient Boosting, reached **98.69% accuracy**, **97.93%
precision**, **97.75% recall** and **97.84% F1-score** for the TV Show class. A leakage experiment
shows that the `duration` field alone makes the task trivial (100% accuracy for every model), so it
was deliberately excluded from the production model. A Netflix-inspired Streamlit dashboard
exposes the dataset, the model comparison and an interactive prediction page. All reported values
come from the actual execution of the code.

## 2. Introduction

Streaming platforms hold large catalogues of titles described by structured metadata. Knowing
whether a title is a Movie or a TV Show is a basic classification task, and it is also a good
exercise in the discipline that matters most in applied machine learning: preventing **target
leakage** and **preprocessing leakage**. In this dataset the answer is hidden in obvious places
(`duration` is "90 min" for movies and "2 Seasons" for shows; genre labels contain "TV" or
"Movies"). A meaningful project must identify and remove such shortcuts rather than report an
inflated score.

## 3. Objectives

1. Inspect the real dataset and handle missing values properly.
2. Build a complete, leakage-free ML pipeline using scikit-learn `Pipeline` and `ColumnTransformer`.
3. Train and compare at least four classifiers and select the best with a justified metric.
4. Evaluate with accuracy, precision, recall, F1-score, confusion matrix and classification report.
5. Save the trained pipeline and support predictions for new user input.
6. Provide a professional Streamlit dashboard, automated tests and complete documentation.

## 4. Dataset

| Property | Value |
|---|---|
| File | `netflix_titles.csv` |
| Rows / columns | 8,790 / 10 |
| Columns | show_id, type, title, director, country, date_added, release_year, rating, duration, listed_in |
| Not present in this copy | cast, description |
| Target | `type` (Movie: 6,126 = 69.7%; TV Show: 2,664 = 30.3%) |
| Release years | 1925 - 2021 |
| Distinct countries / normalised genres | 85 / 32 |

**Missing values.** The file contains no blank cells, but three columns hold placeholder strings
that mean "missing":

| Column | Missing (placeholders) | Percentage |
|---|---|---|
| director | 2,588 ("Not Given") | 29.44% |
| country | 287 | 3.27% |
| title | 1 | 0.01% |

All other columns are complete. No duplicate rows or duplicate `show_id` values were found.

**Data observations that shape the design**

- `duration` is in minutes for all 6,126 Movies and in seasons for all 2,664 TV Shows (perfect leakage).
- Genre labels such as "International TV Shows" and "Horror Movies" reveal the type by name.
- 93.3% of titles without a listed director are TV Shows (2,415 of 2,588), and 96.0% of titles
  with a director are Movies (5,953 of 6,202). This is a data-collection pattern the model can use.

## 5. Methodology

### 5.1 Cleaning (`preprocessing.clean_data`)
Whitespace is stripped; placeholder strings ("Not Given", blanks, "Unknown", "N/A") become real
missing values; rows whose label is not Movie or TV Show are removed; duplicates are dropped; a
duration accidentally stored in the rating column would be moved to its proper column (no such row
exists in this file, but the check protects against it).

### 5.2 Feature engineering (`preprocessing.engineer_features`)
| Feature group | Features |
|---|---|
| Date | year added, month added, gap between release year and year added |
| Director | has_director flag, number of directors |
| Title text | number of characters, number of words |
| Counts | number of countries, number of genres |
| Release | release year |
| Categorical | rating (one-hot encoded) |
| Multi-value text | genres and countries as binary bag-of-tokens (CountVectorizer) |

These steps are stateless (they learn nothing from data), so they are safe to run before splitting.

### 5.3 Leakage prevention
- `type` is the target and is never an input; the code asserts this.
- `show_id` is an identifier and is excluded.
- `duration` is excluded from the production model.
- The words "TV", "Movies", "Shows" and "Series" are removed from genre names.
- Everything learned from data (median imputation, scaling, one-hot categories, vocabularies) lives
  inside the `Pipeline`, so it is fitted on the training split only. Within cross-validation it is
  refitted for every fold.

### 5.4 Train / test split and model selection
A stratified 80/20 split (random seed 42) gives 7,032 training and 1,758 test titles with the same
class ratio. The four models are compared with 5-fold stratified cross-validation of the F1-score
of the TV Show class on the **training data**. The best cross-validated model is selected, and only
then evaluated on the test set, so the test set plays no part in selection.

## 6. Algorithms

| Algorithm | Idea | Settings |
|---|---|---|
| Logistic Regression | Linear model; outputs a class probability using the logistic function | max_iter 3000, balanced class weights |
| Decision Tree | Learns if/else rules by splitting on the most informative features | max_depth 12, min_samples_leaf 3, balanced class weights |
| Random Forest | Many decorrelated trees voting together | 300 trees, balanced class weights |
| Gradient Boosting | Trees added one by one, each correcting the previous errors | 200 trees, learning rate 0.1, max_depth 3 |

Because TV Shows are the minority class (30.3%), the first three models use balanced class weights.
The positive class for precision, recall and F1 is TV Show.

## 7. Results

All values are computed on the held-out test set (1,758 titles: 1,225 Movies and 533 TV Shows).

### 7.1 Model comparison

| Model | Accuracy | Precision | Recall | F1-score | CV F1 (mean +/- std) |
|---|---|---|---|---|---|
| Logistic Regression | 0.9835 | 0.9684 | 0.9775 | 0.9729 | 0.9758 +/- 0.0039 |
| Decision Tree | 0.9869 | 0.9793 | 0.9775 | 0.9784 | 0.9760 +/- 0.0039 |
| Random Forest | 0.9869 | 0.9775 | 0.9794 | 0.9784 | 0.9769 +/- 0.0037 |
| Gradient Boosting | 0.9869 | 0.9793 | 0.9775 | 0.9784 | 0.9793 +/- 0.0024 |

### 7.2 Selected model: Gradient Boosting

Confusion matrix (rows = actual, columns = predicted):

| | Predicted Movie | Predicted TV Show |
|---|---|---|
| Actual Movie | 1214 | 11 |
| Actual TV Show | 12 | 521 |

Classification report:

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| Movie | 0.9902 | 0.9910 | 0.9906 | 1225 |
| TV Show | 0.9793 | 0.9775 | 0.9784 | 533 |
| Macro average | 0.9848 | 0.9843 | 0.9845 | 1758 |
| Weighted average | 0.9869 | 0.9869 | 0.9869 | 1758 |
| Accuracy | | | 0.9869 | 1758 |

Of 1,758 test titles, 1,735 were classified correctly (23 errors: 11 Movies labelled TV Show, 12 TV
Shows labelled Movie).

### 7.3 Feature-set experiment (leakage demonstration)

| Feature set | Logistic Reg. | Decision Tree | Random Forest | Gradient Boosting |
|---|---|---|---|---|
| Production features (no duration) | 0.9835 | 0.9869 | 0.9869 | 0.9869 |
| Without genre information | 0.9494 | 0.9317 | 0.9482 | 0.9494 |
| Production features + duration (leakage) | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

(Accuracy values.) Adding `duration` makes every model perfect, which demonstrates why it must not
be used. Removing genres lowers accuracy to 93.2 - 94.9%, showing that genres carry real signal.

### 7.4 What the model relies on
The largest Gradient Boosting feature importances are `has_director` (0.587), `n_directors`
(0.238), the genres Docuseries (0.037), Documentaries (0.027) and Crime (0.026), then
Children & Family, Stand-Up Comedy and Kids. The director features together account for about
82.5% of the importance.

### 7.5 Discussion
- The three best models differ by at most one or two test predictions, so they are statistically
  indistinguishable on this test set; Gradient Boosting was chosen by its slightly higher and more
  stable cross-validated F1, not by a decisive test-set advantage.
- The high score is partly explained by the director-missing pattern in this dataset. A model that
  relied only on that pattern would still be impressive on this data but would not necessarily
  transfer to a different catalogue.
- Rerunning on other library versions can change individual scores by about one prediction (observed
  for Random Forest in a compatibility check), because tree ensembles are sensitive to
  implementation details.
- The prediction "confidence" shown in the application is the model's probability for the chosen
  class. It is not a guarantee, and the probabilities were not calibrated.

## 8. Software and testing

The application consists of `preprocessing.py`, `train_model.py`, `predict.py` and `app.py`
(Streamlit, five pages). 50 automated tests passed: dataset loading, missing-value handling,
preprocessing and leakage guards, model training (metrics reproduced from the confusion matrix),
prediction output and validation, saved-model loading, and rendering and interaction of every
Streamlit page. The test suite also passed in a clean environment with older library versions
(pandas 2.2, scikit-learn 1.5).

## 9. Conclusion

A leakage-aware pipeline classifies Netflix titles as Movie or TV Show with about 98.7% accuracy
using metadata that does not reveal the answer directly. The project shows the full workflow:
inspecting real data, handling hidden missing values, engineering features, preventing leakage,
comparing models with cross-validation, evaluating on a held-out test set, saving the pipeline and
serving it through a dashboard. The leakage experiment and the director finding show why
understanding the data matters as much as choosing the algorithm.

## 10. Future scope

1. Run an ablation without the director features to measure how much of the accuracy depends on
   this data-collection pattern.
2. Use `cast` and `description` text (TF-IDF or sentence embeddings) when a dataset version that
   includes them is available.
3. Tune hyperparameters with grid or randomised search and calibrate probabilities.
4. Test on newer Netflix data to check how well the model generalises over time.
5. Add model explanation with SHAP values to the dashboard.
6. Extend the task to multi-class prediction (for example genre or rating) and deploy the app online.

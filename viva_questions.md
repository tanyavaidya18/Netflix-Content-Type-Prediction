# Viva Questions and Answers

Numbers quoted below come from the actual run saved in `model/metrics.json`
(test set of 1,758 titles, random seed 42).

## A. Project and problem

**1. What does your project do?**
It predicts whether a Netflix title is a Movie or a TV Show from metadata such as release year,
date added, rating, country, genres and director information. It includes a training pipeline, a
saved model, a prediction function and a Streamlit dashboard.

**2. What type of machine learning problem is this?**
Supervised, binary classification. The target is `type` with two classes: Movie and TV Show.

**3. How is this different from your Task 1 recommendation system?**
Task 1 recommends similar titles (similarity-based, mostly unsupervised). This project learns a
labelled mapping from features to a class and is judged with classification metrics.

**4. Which dataset did you use and what did you find in it?**
`netflix_titles.csv`: 8,790 rows and 10 columns. It has no `cast` or `description` columns, so I did
not use them. 6,126 titles are Movies (69.7%) and 2,664 are TV Shows (30.3%).

## B. Data handling

**5. How did you handle missing values?**
The file has no blank cells, but `director` has 2,588 "Not Given" placeholders (29.44%), `country`
has 287 and `title` has 1. I convert such placeholders to real missing values during cleaning.
Inside the pipeline, missing numbers are filled with the median, and missing ratings with
"Unknown". Those fill values are learned from the training split only.

**6. What is target leakage? Where could it happen here?**
Leakage means a feature contains information that would not be available at prediction time or
that directly reveals the answer. Here, `duration` is "min" for every Movie and "Season(s)" for every
TV Show, and genre names contain words like "TV" and "Movies". I excluded `duration` and removed
those words from genre names. `type` and `show_id` are never used as features.

**7. How did you prove that duration is leakage?**
I ran an experiment with the same split and models, adding duration. Every model reached 100%
accuracy, compared with 98.35% - 98.69% without it.

**8. What is preprocessing leakage and how did you avoid it?**
It happens when statistics from the test data (for example a median or scaling values) influence
training. I put imputation, scaling, one-hot encoding and vocabularies inside a scikit-learn
`Pipeline` with a `ColumnTransformer`. They are fitted on training data only, and refitted inside each
cross-validation fold.

**9. Why use a stratified split?**
The classes are imbalanced (about 70% / 30%). Stratification keeps the same ratio in the training and
test sets, so the evaluation is fair and comparable.

**10. Which features did you engineer?**
Year and month added, the gap between release year and year added, whether a director is listed and
how many, title length and word count, number of countries and genres, one-hot rating, and
bag-of-tokens columns for genres and countries.

## C. Models and metrics

**11. Which models did you train and why?**
Logistic Regression (simple, interpretable baseline), Decision Tree (rule-based), Random Forest
(many trees, reduces variance) and Gradient Boosting (sequential trees, often the strongest on
tabular data).

**12. Explain accuracy, precision, recall and F1-score.**
Accuracy is the share of correct predictions. Precision (for TV Show) is the share of predicted TV
Shows that really are TV Shows. Recall is the share of real TV Shows that the model found. F1 is
the harmonic mean of precision and recall.

**13. Why is accuracy alone not enough?**
With a 70 / 30 class split, a model that always answers "Movie" would already be about 70% accurate
while never finding a TV Show. Precision, recall and F1 for the minority class expose this.

**14. What is a confusion matrix? Explain yours.**
A table of actual versus predicted classes. For Gradient Boosting: 1214 Movies and 521 TV Shows were
classified correctly; 11 Movies were labelled TV Show and 12 TV Shows were labelled Movie.

**15. Which model did you select and how?**
Gradient Boosting, because it had the highest 5-fold cross-validated F1 on the training data
(0.9793). The test set was not used for selection, which keeps the final test result unbiased.

**16. Gradient Boosting, Random Forest and Decision Tree have the same accuracy. Is the winner really better?**
Not decisively. They differ by one or two test predictions (accuracy 0.9869 for all three), so they
are effectively tied. Gradient Boosting was chosen on its slightly higher and more stable
cross-validated score. I state this openly in the report.

**17. What are the final test results?**
Gradient Boosting: accuracy 0.9869, precision 0.9793, recall 0.9775, F1 0.9784 (TV Show as the
positive class); 23 errors out of 1,758 test titles.

**18. What does the "confidence" in the app mean?**
It is the model's predicted probability for the chosen class. It is an estimate learned from the
training data, not a guarantee, and it has not been calibrated.

## D. Insights and limitations

**19. What does the model rely on most?**
`has_director` (importance 0.587) and `n_directors` (0.238), then genres such as Docuseries,
Documentaries and Crime. In this dataset 93.3% of titles with no listed director are TV Shows.

**20. Is that a problem?**
It is a limitation. The pattern comes from how the dataset was collected, so part of the high score
may not transfer to other catalogues. A good next step is an ablation without director features.

**21. What happens if the user leaves the director blank in the app?**
The model leans towards "TV Show" because of the pattern above. The app shows a note explaining this.

**22. Why is duration not an input in the prediction form?**
Because it would give the answer away (leakage). A real use case for this model is predicting the
type when duration is not yet known.

## E. Engineering

**23. Why save the whole pipeline instead of only the classifier?**
The saved pipeline contains the feature engineering, imputation, scaling, encoding
and the classifier. New raw input can be passed directly and is transformed exactly as in training.

**24. What happens with a category the model never saw (a new rating or country)?**
`OneHotEncoder(handle_unknown="ignore")` and the vocabulary-based `CountVectorizer` ignore unseen
values instead of crashing. A test covers this.

**25. How did you test the project?**
50 pytest tests cover data loading, missing-value handling, preprocessing and leakage guards, model
training (accuracy, precision and recall are recomputed from the confusion matrix), prediction
output and validation, saved-model loading, and all five Streamlit pages through `AppTest`.

**26. How would you improve the project?**
Run the no-director ablation, use `cast` / `description` text if available, tune hyperparameters,
calibrate probabilities, add SHAP explanations, validate on newer data and deploy the app online.

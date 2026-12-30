# Machine Learning Collection

## Base summary

This folder contains a collection of supervised machine-learning examples, datasets, notebooks, and worksheets. The examples cover classification and regression with decision trees, K-nearest neighbors (KNN), linear and logistic regression, Naive Bayes, random forests, support vector machines (SVM), and XGBoost.

The smaller exercises use datasets about diabetes, cars, iris flowers, student performance, bank marketing, loan approval, spam, banknotes, heart disease, Titanic survival, wine, fraud, and news articles. The `project` folder is a larger non-communicable-disease (NCD) risk-modelling project covering diabetes and cardiovascular disease (CVD).

The original files are kept in their original subfolders. This README and [`project/README.md`](project/README.md) are the only documentation files added to this mirrored copy; the existing Python and data files have not been edited.

## Folder guide

- `Decision Tree/` — decision-tree classification and car-price regression exercises.
- `KNN/` — iris classification and house-price regression.
- `Linear Regression/` — student-score regression and related notebooks/data.
- `logistic Regression/` — bank marketing and loan-approval classification.
- `naive bayes/` — spam and banknote classification.
- `project/` — NCD diabetes/CVD modelling system and its datasets.
- `Random forrest/` — heart-disease, Titanic-survival, and wine examples.
- `svm/` — heart-disease, credit-card-fraud, and fake/real-news examples.
- `xgboost/` — credit-card-fraud classification.

## Python file descriptions

These are brief descriptions of all 19 Python scripts present in the original folder.

### Decision Tree

- `Decision Tree/Classification/diabetes.py` — prepares selected glucose, BMI, blood-pressure, and age features; fits a decision-tree classifier; reports classification metrics and plots a confusion matrix, tree, feature importance, and depth comparisons. It also predicts an example patient. This demonstrates interpretable tree-based diabetes classification.
- `Decision Tree/Classification/weather.py` — loads the weather data, inspects its values and types, and fills missing humidity and temperature values with their medians. The current script ends at preprocessing; it does not yet train or evaluate a weather model.
- `Decision Tree/Regressor/car.py` — cleans car specification fields that include units, removes duplicate rows, one-hot encodes categories, and fits decision-tree regressors for selling price. It compares tree depths, evaluates the chosen model, plots feature importance/tree structure, and predicts an example car price.

### K-nearest neighbors

- `KNN/iris.py` — standardizes flower measurements, uses cross-validation to explore neighbor counts, evaluates a KNN iris classifier, and displays a confusion matrix and classification report. It also predicts a sample flower species; the final estimator is configured with `k=10`.
- `KNN/regression/houseprices.py` — explores a house-price dataset and uses standardized KNN regression to predict price per unit area. It searches neighbor counts with cross-validation, evaluates errors and residuals, estimates permutation feature importance, and predicts prices for sample houses.

### Linear and logistic regression

- `Linear Regression/student_efficiency.py` — fits a multiple linear-regression model to predict a student's current score from study hours, attendance, previous score, and learning efficiency. It reports coefficients and regression metrics, predicts an example score, and contains commented-out plotting experiments.
- `logistic Regression/BInary/bank.py` — trains a logistic-regression pipeline to classify whether a bank-marketing client subscribes to a term deposit. It scales numeric fields, one-hot encodes categories, evaluates predictions, and estimates subscription probabilities for example applicants.
- `logistic Regression/BInary/loan_approval.py` — trains a logistic-regression pipeline to predict loan approval from applicant income, loan amount/term, credit history, and employment status. It encodes and scales the input features, reports classification metrics, and predicts an example application.

### Naive Bayes

- `naive bayes/spam.py` — combines a word-count vectorizer with Multinomial Naive Bayes to classify SMS messages as spam or not spam. It reports evaluation metrics and includes a helper that classifies example messages.
- `naive bayes/Gaussian Naive Bayes/bank.py` — removes duplicate banknote records, explores their numeric features, and trains a Gaussian Naive Bayes classifier to distinguish the two banknote classes. This applies the Gaussian variant to continuous measurements.

### NCD project

- `project/models.py` — provides the main NCD project workflow: dataset checks and plots; diabetes-status classification; CVD-risk-category classification; CVD 10-year-risk regression; model comparisons; and interactive predictions. It compares LightGBM, XGBoost, and Random Forest models. The detailed project description is in [`project/README.md`](project/README.md).
- `project/modeltest.py` — prepares mixed numeric/categorical data and benchmarks several classification and regression algorithms for selected NCD targets. It prints performance metrics and comparison tables. The file loads its dataset from a user-specific Downloads path, so that path may need to be adjusted in another environment.

### Random forest

- `Random forrest/heart.py` — cleans missing-value markers in heart-disease measurements, explores the data, and trains random-forest models for the original disease classes and a collapsed disease/no-disease target. It reports metrics, feature importance, and ROC results for the binary model.
- `Random forrest/titanic.py` — fills missing passenger ages, explores survival patterns, and trains a random-forest classifier using passenger class, sex, age, family aboard, and fare. It reports classification metrics and predicts the survival of an example passenger.
- `Random forrest/wine.py` — explores wine measurements and demonstrates both random-forest regression (predicting alcohol content) and classification (predicting wine class). It evaluates the models, plots diagnostics, predicts sample records, and compares classifier tree counts.

### Support vector machines

- `svm/heart.py` — converts the heart-disease target to a binary disease/no-disease label and trains a scaled RBF-kernel SVM. It evaluates classification, explores cross-validation scores, plots ROC performance, and estimates feature importance using permutation.
- `svm/credit card/credit.py` — trains a class-balanced linear SVM to detect fraudulent card transactions. It reports classification results, plots ROC and precision-recall curves, and inspects feature weights.
- `svm/fake real news/fake.py` — removes duplicate news articles, explores class-specific word frequencies, and uses TF-IDF features with a linear-kernel SVM to classify articles as fake or real.

### XGBoost

- `xgboost/credit.py` — trains an XGBoost classifier to detect fraudulent card transactions. It reports classification results and plots ROC and precision-recall curves to assess performance on the fraud target.

## Data, notebooks, and project details

CSV, XLSX, PDF, DOCX, ZIP, and notebook files are retained alongside the scripts they support. The detailed description of the NCD project's datasets, modelling tasks, workflow, and run considerations is in [`project/README.md`](project/README.md).

## Important run note

Several scripts refer to files using absolute Windows paths from the original machine. When running the copied folder elsewhere, those existing paths may need to be made valid. The source scripts were intentionally left unchanged for this copy.

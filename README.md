# Automated ML Pipeline

A Streamlit application that takes a raw tabular dataset and automatically preprocesses it, trains a set of scikit-learn models, evaluates and compares them, and exports the best-performing model — with no code changes required per dataset.

## Technical Overview

The app is a single-page Streamlit tool (`app.py`) built on scikit-learn `Pipeline`/`ColumnTransformer` objects. A user uploads a CSV, picks a target column, and the app infers whether the task is classification or regression, builds an appropriate preprocessing pipeline, trains several candidate models, scores them with holdout and cross-validation metrics, and lets the user download the best one as a `.pkl` file.

## Problem Statement

Training and comparing multiple ML models on a new dataset normally means repeating the same boilerplate: deciding on classification vs. regression, handling missing values, encoding categorical columns, scaling numeric columns, splitting the data, fitting several candidate models, scoring them consistently, and picking a winner. Doing this by hand for every new dataset is repetitive and error-prone, especially for quick exploratory comparisons.

## Proposed Solution

The app automates that workflow end to end:

1. **Upload** a CSV through a Streamlit file uploader.
2. **Select a target column** from a dropdown of the dataset's columns.
3. **Detect the problem type automatically** — if the target is an object dtype or has 10 or fewer unique values it is treated as classification, otherwise as regression.
4. **Preprocess features automatically** — numeric and categorical columns are split out and routed through separate `ColumnTransformer` branches.
5. **Train a fixed "model zoo"** appropriate to the detected problem type.
6. **Evaluate every model** on a held-out test split and (when there are enough samples) via cross-validation.
7. **Pick the best model** by F1 score (classification) or R² (regression), refit it on the training data, and let the user download it as a `.pkl` file.
8. **Visualize results** with a confusion matrix (classification) or an actual-vs-predicted scatter plot (regression).

## Key Features

All of the following are implemented in `app.py` and verified against the code:

- **Upload-based dataset handling** — users upload a CSV dataset which is read directly with pandas; no dataset is hardcoded into the app.
- **Automatic problem-type detection** — classification is chosen when the target column's dtype is `object` or it has 10 or fewer unique values, regression otherwise.
- **Robust preprocessing pipeline** — numeric features go through mean imputation and standard scaling, categorical features go through most-frequent imputation and one-hot encoding, and both are combined in a single `ColumnTransformer`.
- **Safe train/test splitting** — for classification, the split is stratified only when every class has at least 2 samples, falling back to a random split with a warning otherwise.
- **A controlled model zoo per problem type** — classification trains Logistic Regression, KNN, SVM, Decision Tree, Random Forest, and AdaBoost; regression trains Linear, Ridge, and Lasso Regression plus Decision Tree and Random Forest Regressors.
- **Per-model evaluation with graceful failure handling** — each model is fit and scored inside a try/except block, so a model that fails during training is skipped with a warning instead of crashing the app.
- **Dynamic cross-validation** — the number of CV folds for classification is capped by the smallest class size, and cross-validation is skipped with a warning when there aren't enough samples; the same fold-count safeguard is applied for regression.
- **Metrics per problem type** — classification reports accuracy, weighted precision, weighted recall, and weighted F1 score; regression reports RMSE and R² score.
- **Automatic best-model selection** — classification results are sorted by F1 score and the top model is chosen; regression results are sorted by R² score.
- **Model export** — the best model's pipeline is refit and saved to `models/best_model.pkl`, which is then offered to the user as a download button.
- **Evaluation visualizations** — a confusion-matrix heatmap for classification, or an actual-vs-predicted scatter plot for regression, both rendered with Matplotlib/Seaborn inside Streamlit.

## Technology Stack

Taken directly from `requirements.txt` and the imports in `app.py`:

- **Frontend / app framework:** Streamlit
- **Data handling:** pandas, NumPy
- **Machine learning:** scikit-learn (`Pipeline`, `ColumnTransformer`, `SimpleImputer`, `StandardScaler`, `OneHotEncoder`, linear models, KNN, SVM, decision trees, Random Forest, AdaBoost)
- **Visualization:** Matplotlib, Seaborn
- **Model persistence:** joblib

## Installation

```bash
git clone https://github.com/nishi-kasat/Automated-ML-Pipeline-with-Streamlit
cd Automated-ML-Pipeline-with-Streamlit
pip install -r requirements.txt
```

## Usage

```bash
streamlit run app.py
```

1. Open the app in your browser (Streamlit will print the local URL).
2. Upload a CSV file.
3. Select the target column from the dropdown.
4. Review the detected problem type, the model comparison table, and the evaluation visualization.
5. Download the best-performing model as a `.pkl` file.

## Limitations

- Only CSV uploads are supported; there is no support for other tabular formats (Excel, Parquet, etc.).
- The model zoo and preprocessing steps are fixed in code — there is no UI for choosing which models to train or customizing preprocessing.
- Problem-type detection is a simple heuristic (object dtype or ≤10 unique values implies classification), which can misclassify some numeric-but-categorical or high-cardinality-categorical targets.
- No hyperparameter tuning is performed; each model uses scikit-learn's default parameters.
- Every run retrains all models from scratch — there is no caching of results between runs or datasets.
- The exported model file (`models/best_model.pkl`) is overwritten on every run rather than versioned.

## Future Scope

- Allow user-configurable model selection and hyperparameter search (e.g., grid/random search).
- Support additional file formats and larger-than-memory datasets.
- Add persistence/versioning for trained models and run history.
- Expose feature-importance and SHAP-style explainability views alongside the evaluation metrics.

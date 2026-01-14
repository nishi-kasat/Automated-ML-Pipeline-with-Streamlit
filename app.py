import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, mean_squared_error, r2_score
)

from sklearn.linear_model import (
    LogisticRegression, LinearRegression, Ridge, Lasso
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import (
    DecisionTreeClassifier, DecisionTreeRegressor
)
from sklearn.ensemble import (
    RandomForestClassifier, AdaBoostClassifier, RandomForestRegressor
)

# --------------------------------------------------
# Page Configuration
# --------------------------------------------------
st.set_page_config(page_title="Automated ML Pipeline", layout="wide")
st.title("Automated Machine Learning Pipeline")
st.write("Upload a CSV dataset to automatically train, evaluate, and compare ML models.")

# --------------------------------------------------
# File Upload
# --------------------------------------------------
uploaded_file = st.file_uploader("Upload CSV Dataset", type=["csv"])

if uploaded_file is None:
    st.info("Waiting for dataset upload...")
    st.stop()

# --------------------------------------------------
# Load Dataset
# --------------------------------------------------
try:
    df = pd.read_csv(uploaded_file)
except Exception:
    st.error("Unable to read the uploaded CSV file.")
    st.stop()

if df.shape[1] < 2:
    st.error("Dataset must contain at least one feature and one target column.")
    st.stop()

st.subheader("Dataset Preview")
st.dataframe(df.head())

# --------------------------------------------------
# Target Selection
# --------------------------------------------------
target_col = st.selectbox("Select Target Column", df.columns)

X = df.drop(columns=[target_col])
y = df[target_col]

if y.isnull().all():
    st.error("Selected target column contains only missing values.")
    st.stop()

# --------------------------------------------------
# Problem Type Detection
# --------------------------------------------------
if y.dtype == "object" or y.nunique() <= 10:
    problem_type = "classification"
    st.success("Detected Problem Type: Classification")
else:
    problem_type = "regression"
    st.success("Detected Problem Type: Regression")

# --------------------------------------------------
# Feature Separation
# --------------------------------------------------
numeric_features = X.select_dtypes(include=["int64", "float64"]).columns
categorical_features = X.select_dtypes(include=["object"]).columns

if len(numeric_features) == 0 and len(categorical_features) == 0:
    st.error("No usable features found in dataset.")
    st.stop()

# --------------------------------------------------
# Preprocessing Pipelines
# --------------------------------------------------
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="mean")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features)
])

# --------------------------------------------------
# Train-Test Split (ROBUST VERSION)
# --------------------------------------------------
if problem_type == "classification":
    # Check if stratification is possible
    if y.value_counts().min() >= 2:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
    else:
        st.warning(
            "Some classes have only 1 sample. Stratified split is not possible. "
            "Using random split instead."
        )
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
else:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

# --------------------------------------------------
# Model Zoo
# --------------------------------------------------
if problem_type == "classification":
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "KNN": KNeighborsClassifier(),
        "SVM": SVC(probability=True),
        "Decision Tree": DecisionTreeClassifier(),
        "Random Forest": RandomForestClassifier(),
        "AdaBoost": AdaBoostClassifier()
    }
else:
    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(),
        "Lasso Regression": Lasso(),
        "Decision Tree Regressor": DecisionTreeRegressor(),
        "Random Forest Regressor": RandomForestRegressor()
    }

# --------------------------------------------------
# Training & Evaluation
# --------------------------------------------------
st.subheader("Model Evaluation Results")
results = []

for name, model in models.items():
    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("model", model)
    ])

    try:
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)
    except Exception:
        st.warning(f"{name} failed during training.")
        continue

    if problem_type == "classification":
        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds, average="weighted", zero_division=0)
        rec = recall_score(y_test, preds, average="weighted")
        f1 = f1_score(y_test, preds, average="weighted")

        # Dynamic CV
        min_class_size = y_train.value_counts().min()
        cv_folds = min(5, min_class_size)

        if cv_folds < 2:
            cv = np.nan
            st.warning(f"Not enough samples for cross-validation in {name}.")
        else:
            cv = cross_val_score(pipeline, X_train, y_train, cv=cv_folds).mean()

        results.append([name, acc, prec, rec, f1, cv])

    else:
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2 = r2_score(y_test, preds)

        cv_folds = min(5, len(X_train))
        if cv_folds < 2:
            cv = np.nan
            st.warning(f"Not enough samples for cross-validation in {name}.")
        else:
            cv = cross_val_score(pipeline, X_train, y_train, cv=cv_folds, scoring="r2").mean()

        results.append([name, rmse, r2, cv])

# --------------------------------------------------
# Results Table & Best Model
# --------------------------------------------------
if problem_type == "classification":
    results_df = pd.DataFrame(
        results,
        columns=["Model", "Accuracy", "Precision", "Recall", "F1 Score", "CV Score"]
    )
    best_model_name = results_df.sort_values(
        "F1 Score", ascending=False
    ).iloc[0]["Model"]
else:
    results_df = pd.DataFrame(
        results,
        columns=["Model", "RMSE", "R2 Score", "CV Score"]
    )
    best_model_name = results_df.sort_values(
        "R2 Score", ascending=False
    ).iloc[0]["Model"]

st.dataframe(results_df)
st.success(f"Best Performing Model: {best_model_name}")

# --------------------------------------------------
# Retrain Best Model & Save
# --------------------------------------------------
best_model = models[best_model_name]

final_pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("model", best_model)
])

final_pipeline.fit(X_train, y_train)
joblib.dump(final_pipeline, "models/best_model.pkl")

with open("models/best_model.pkl", "rb") as f:
    st.download_button(
        "Download Best Model",
        f,
        file_name="best_model.pkl"
    )

# --------------------------------------------------
# Visualizations
# --------------------------------------------------
st.subheader("Evaluation Visualizations")

if problem_type == "classification":
    cm = confusion_matrix(y_test, final_pipeline.predict(X_test))
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_title("Confusion Matrix")
    st.pyplot(fig)
else:
    preds = final_pipeline.predict(X_test)
    fig, ax = plt.subplots()
    ax.scatter(y_test, preds)
    ax.set_xlabel("Actual Values")
    ax.set_ylabel("Predicted Values")
    ax.set_title("Actual vs Predicted")
    st.pyplot(fig)

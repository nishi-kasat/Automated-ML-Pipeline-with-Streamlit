# Automated Machine Learning Pipeline Platform

This project implements an end-to-end automated machine learning pipeline using Streamlit and scikit-learn. It allows users to upload tabular datasets, automatically determines the problem type, preprocesses data, trains multiple ML models, evaluates them, and exports the best-performing model.

## Key Features
- Upload-based dataset handling (no hardcoding)
- Automatic classification vs regression detection
- Robust preprocessing pipeline
- Controlled model zoo
- Model evaluation with metrics and visualizations
- Best model selection and export

## Tech Stack
- Frontend: Streamlit
- Backend: Python
- Machine Learning: scikit-learn
- Visualization: Matplotlib, Seaborn
- Model Persistence: joblib

## How to Run
```bash
pip install -r requirements.txt
streamlit run app.py

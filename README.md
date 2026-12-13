# 🛒 Walmart Sales Prediction Project

This project implements an end-to-end machine learning pipeline to predict weekly sales. It includes data preprocessing, feature engineering, model selection, and optimization using feature importance.

---

## 📁 Project Structure

- `datacleaning.ipynb` → Data ingestion, merging, preprocessing  
- `modeltraining.ipynb` → Model training, evaluation, optimization  
- `models/`
  - `best_model_top.pkl`
  - `encoder_top.pkl`
  - `model_top_features.pkl`
  - `raw_top_features.pkl`

---

## 🛠️ Data Cleaning & Preprocessing

The dataset is built by combining:
- `features.csv`
- `stores.csv`
- `train.csv`

### Key Steps

- **Dataset Merging**
  - Joined on `Store`, `Date`, `IsHoliday` (left join)

- **Missing Value Handling**
  - Filled `MarkDown` columns with `0`
  - Applied forward fill (`ffill`) for:
    - CPI
    - Unemployment (grouped by Store)

- **Feature Engineering**
  - Extracted:
    - Year
    - Month
    - Week (from Date column)

- **Data Transformation**
  - Converted `IsHoliday` to integer (0/1)

---

## 🤖 Model Training & Evaluation

### Data Splitting

- Chronological split by whole dates into 70% training, 15% validation, and 15%
  test sets.
- The Random Forest is trained on the training partition. The validation
  partition reports generalization during training, and the test partition is
  reserved for final reported metrics.

---

## 📊 Exploratory Notebook Baseline (80/20 Split)

| Model              | MAE     | RMSE     | R²     |
|-------------------|---------|----------|--------|
| Random Forest     | 1813.39 | 3764.04  | 0.9706 |
| XGBoost           | 3459.77 | 5676.10  | 0.9332 |
| Linear Regression | 14542.03| 20898.35 | 0.0950 |

The deployment training script uses a separate chronological
train/validation/test evaluation; its held-out test metrics are generated
with the current model artifacts.

---

## ⚙️ Feature Importance & Optimization

Top important features identified using permutation importance:

- Dept
- Size
- Store
- CPI
- Week
- Unemployment
- Type

The model was retrained using only these features.

The training script writes MAE, RMSE, and R² from the held-out test set to
`models/model_metrics.json`; the app reads these values rather than displaying
stale hard-coded metrics.

---

## 🚀 Deployment Artifacts

Saved in `models/` for production use:

- `best_model_top.pkl` → Trained model  
- `encoder_top.pkl` → One-hot encoder  
- `model_top_features.pkl` → Processed features  
- `raw_top_features.pkl` → Input features  
- `model_metrics.json` → Held-out test metrics

---

## 🧠 Tech Stack

- Python  
- Pandas, NumPy  
- Scikit-learn  
- XGBoost  
- Jupyter Notebook  

---

## Reproducible deployment environment

The checked-in Random Forest and encoder artifacts were serialized with
Scikit-learn 1.7.2. Keep the training and inference Scikit-learn versions
identical because these `joblib` artifacts are not guaranteed to load across
Scikit-learn versions.

- Use Python 3.11 for both training and deployment.
- Install the pinned dependencies from `requirements.txt`.
- In Streamlit Community Cloud, select Python 3.11 in the app's **Advanced
  settings**; the Python version is configured there, not in `requirements.txt`.
- From the repository root, run `python -m src.train --rebuild-data` to rebuild
  `data/final_train.csv`, train and validate the model, and regenerate the
  deployment artifacts. This script is the canonical artifact-generation
  workflow; the notebooks are for interactive exploration and do not write
  deployment artifacts.
- Run the app locally from the repository root with
  `streamlit run src/app.py`.

## 📌 Future Improvements

- Hyperparameter tuning (GridSearch, Optuna)
- Time-series models (ARIMA, Prophet)
- Streamlit / FastAPI deployment
- Real-time prediction pipeline

---

## ⭐ Summary

A complete ML pipeline for sales forecasting with strong performance using Random Forest and feature optimization.
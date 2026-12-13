import json
import math
import os

import joblib
from fastapi import FastAPI, HTTPException

if __package__:
    from .utils import preprocess_input
else:
    from utils import preprocess_input

# 1. PATH CONFIGURATION
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOCAL_DIR = os.path.join(BASE_DIR, "..", "models")

def get_local_file(filename):
    path = os.path.join(LOCAL_DIR, filename)
    
    if not os.path.exists(path):
        raise FileNotFoundError(f"{filename} not found in {LOCAL_DIR}")
    
    return path

# --- LOAD SEQUENCE ---
try:
    m_path = get_local_file("best_model_top.pkl")
    e_path = get_local_file("encoder_top.pkl")
    f_path = get_local_file("model_top_features.pkl")

    model = joblib.load(m_path)
    encoder = joblib.load(e_path)
    model_features = joblib.load(f_path)
    with open(get_local_file("model_metrics.json"), encoding="utf-8") as metrics_file:
        model_metrics = json.load(metrics_file)

    if model_features != list(model.feature_names_in_):
        raise ValueError(
            "Model feature names or order do not match model_top_features.pkl."
        )

    encoded_features = list(encoder.get_feature_names_out(["Type"]))
    if model_features[-len(encoded_features):] != encoded_features:
        raise ValueError(
            "Encoder output names or order do not match model_top_features.pkl."
        )
    if (
        not isinstance(model_metrics, dict)
        or set(model_metrics) != {"MAE", "RMSE", "R2"}
        or any(
            not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in model_metrics.values()
        )
    ):
        raise ValueError("model_metrics.json must contain finite MAE, RMSE, and R2 values.")

    print("✅ All models loaded successfully from local storage.")

except Exception as e:
    print(f"❌ Initialization Error: {e}")
    raise e  # important: crash early instead of silent failure

# --- INTERNAL LOGIC ---
def predict_internal(data_dict):
    df = preprocess_input(data_dict, encoder, model_features)
    prediction = model.predict(df)[0]
    return float(prediction)

# --- FASTAPI ---
app = FastAPI()

@app.post("/predict")
def predict_endpoint(data: dict):
    try:
        res = predict_internal(data)
        return {"prediction": res}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
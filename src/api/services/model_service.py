from functools import lru_cache
from pathlib import Path
import joblib
import pandas as pd
from feature_engineering import Feature_Engineering
from src.api.services.shap_service import shap_explain
from src.utils.drift_window import add_transaction_to_window, get_window
from src.utils.redis_client import redis_client
from src.utils.drift_detector import calculate_drift
from src.utils.risk import (
    calculate_shap_strength,
    adaptive_threshold,
    calculate_risk_score,
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR.parent / "models" / "fraud_model_SMOTE_improved.joblib"
FE_MODEL_PATH = BASE_DIR.parent / "models" / "feature_engineering.pkl"


@lru_cache
def load_model():
    if MODEL_PATH.exists:
        return joblib.load(MODEL_PATH)
    else:
        return None


@lru_cache
def load_fe_model():
    if FE_MODEL_PATH.exists:
        return joblib.load(FE_MODEL_PATH)
    else:
        return None


def predict_model(payload):
    fe = load_fe_model()
    model = load_model()

    if model and fe:
        sample = pd.DataFrame([payload])
        sample_1, _ = fe.transform(sample)

        add_transaction_to_window(redis_client, sample_1)
        window_df = get_window(redis_client)
        drift_score = calculate_drift(window_df)

        result = model.predict(sample_1)[0]
        shap_values_1 = shap_explain(sample_1)
        shap_values = dict(zip(sample_1.columns, shap_values_1))

        shap_strength = calculate_shap_strength(shap_values)
        threshold = adaptive_threshold(drift_score, shap_strength)
        risk_score = calculate_risk_score(result, drift_score, shap_strength)
        is_fraud = int(risk_score > threshold)

        return {
            "prediction_score": float(result),
            "risk_score": float(risk_score),
            "drift_score": float(drift_score),
            "shap_strength": float(shap_strength),
            "threshold": float(threshold),
            "isFraud": is_fraud,
            "shap_values": shap_values,
        }
    else:
        return None

import numpy as np


def calculate_shap_strength(shap_values):
    return float(np.sum(np.abs(list(shap_values.values()))))


def adaptive_threshold(drift_score, shap_strength):
    threshold = 0.08

    if drift_score > 0.10:
        threshold -= 0.01

    if drift_score > 0.25:
        threshold -= 0.02

    if shap_strength > 10:
        threshold -= 0.01

    if shap_strength > 20:
        threshold -= 0.02

    return max(threshold, 0.03)


def calculate_risk_score(prediction_score, drift_score, shap_strength):
    return prediction_score + 0.20 * drift_score + 0.005 * shap_strength


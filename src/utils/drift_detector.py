# drift_detector.py

import joblib
from pathlib import Path
import numpy as np

from src.utils.psi import psi
BASE_DIR = Path(__file__).resolve().parent
REFERENCE_PATH = BASE_DIR.parent / "api" / "models" / "reference_distribution.pkl"

DRIFT_FEATURES = [
    "TransactionAmt",
    "card1_freq",
    "amt_to_mean",
    "dist1_log",
    "C1",
    "C13",
    "D1",
    "D15",
]

reference_distribution = joblib.load(REFERENCE_PATH)

def calculate_drift(
    window_df
):
    if len(window_df) < 100:
        return 0.0

    scores = []

    for col in DRIFT_FEATURES:

        if col not in window_df:
            continue

        drift = psi(
            reference_distribution[col],
            window_df[col].values
        )
        print(col, drift)

        scores.append(drift)

    if not scores:
        return 0.0

    return float(
        np.mean(scores)
    )
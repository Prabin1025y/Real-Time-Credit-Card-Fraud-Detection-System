
import joblib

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


def save_reference_distribution(train_df):
    reference = {}

    for col in DRIFT_FEATURES:
        reference[col] = train_df[col].values

    joblib.dump(
        reference,
        "reference_distribution.pkl"
    )
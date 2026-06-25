# redis_client.py

import redis
from pathlib import Path
import pandas as pd
from src.utils.drift_window import add_transaction_to_window

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR.parent / "data" / "bootstrap_data.csv"

redis_client = redis.Redis(host="localhost", port=6379, db=0, decode_responses=True)


def bootstrap_redis():
    print(f"Bootstraping redis client with data in {DATA_PATH}")
    bootstrap_data = pd.read_csv(DATA_PATH)
    for _, row in bootstrap_data.iterrows():
        add_transaction_to_window(redis_client,pd.DataFrame([row]))

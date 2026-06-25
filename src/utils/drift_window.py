# drift_window.py

import json
import pandas as pd

WINDOW_SIZE = 1000

REDIS_KEY = "fraud:window"

def add_transaction_to_window(
    redis_client,
    transaction_df
):
    row = (
        transaction_df
        .iloc[0]
        .to_dict()
    )

    redis_client.lpush(
        REDIS_KEY,
        json.dumps(row)
    )

    redis_client.ltrim(
        REDIS_KEY,
        0,
        WINDOW_SIZE - 1
    )

def get_window(
    redis_client
):
    rows = redis_client.lrange(
        REDIS_KEY,
        0,
        WINDOW_SIZE - 1
    )

    if not rows:
        return pd.DataFrame()

    data = [
        json.loads(x)
        for x in rows
    ]

    return pd.DataFrame(data)
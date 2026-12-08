import pandas as pd

from machineguard.dashboard.api_client import API_BASE_URL
from machineguard.models.health import classify_health_state, compute_health_score

import httpx


def load_measurements():
    response = httpx.get(
        f"{API_BASE_URL}/measurements",
        timeout=30.0,
    )

    response.raise_for_status()

    measurements = response.json()

    dataframe = pd.DataFrame(measurements)

    if not dataframe.empty:
        dataframe["timestamp"] = pd.to_datetime(
            dataframe["timestamp"]
        )
        dataframe["health_score"] = (
            dataframe["anomaly_score"]
            .map(compute_health_score, na_action="ignore")
            .astype(float)
        )
        dataframe["health_state"] = dataframe["health_score"].map(
            classify_health_state, na_action="ignore"
        )

    return dataframe
import pandas as pd

from machineguard.dashboard.api_client import API_BASE_URL
from machineguard.models.health import classify_health_state, compute_health_score
from machineguard.models.rul import estimate_rul
from machineguard.models.smoothing import smooth_health_scores
from machineguard.models.trend import (
    HOURS_PER_DAY,
    classify_health_trend,
    estimate_health_trend,
)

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
            dataframe["timestamp"], format="ISO8601"
        )
        dataframe["health_score"] = (
            dataframe["anomaly_score"]
            .map(compute_health_score, na_action="ignore")
            .astype(float)
        )
        dataframe["health_state"] = dataframe["health_score"].map(
            classify_health_state, na_action="ignore"
        )
        health_scores = dataframe.set_index("timestamp")["health_score"]
        dataframe["smoothed_health_score"] = smooth_health_scores(
            health_scores
        ).to_numpy()
        dataframe["smoothed_health_state"] = dataframe["smoothed_health_score"].map(
            classify_health_state, na_action="ignore"
        )
        smoothed_scores = dataframe.set_index("timestamp")["smoothed_health_score"]
        dataframe["health_change_per_hour"] = estimate_health_trend(
            smoothed_scores
        ).to_numpy()
        dataframe["health_change_per_24h"] = (
            dataframe["health_change_per_hour"] * HOURS_PER_DAY
        )
        dataframe["health_trend"] = dataframe["health_change_per_24h"].map(
            classify_health_trend, na_action="ignore"
        )
        estimates = estimate_rul(smoothed_scores)
        for column in estimates:
            dataframe[column] = estimates[column].array

    return dataframe
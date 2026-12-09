from dataclasses import dataclass

import pandas as pd

from machineguard.models.health import classify_health_state, compute_health_score
from machineguard.models.rul import estimate_rul
from machineguard.models.smoothing import smooth_health_scores
from machineguard.models.trend import (
    HOURS_PER_DAY,
    classify_health_trend,
    estimate_health_trend,
)
from machineguard.services.maintenance import recommend_maintenance


@dataclass(frozen=True)
class Bearing:
    id: int
    name: str
    channel_index: int
    axis: str = "X"
    experiment: str = "IMS Set 1"


PRIMARY_BEARING = Bearing(1, "Bearing 4", 6)
BEARINGS = {
    bearing.id: bearing for bearing in (
        PRIMARY_BEARING, Bearing(2, "Bearing 1", 0), Bearing(3, "Bearing 2", 2),
        Bearing(4, "Bearing 3", 4),
    )
}


def smoothed_health(anomaly_scores):
    health = anomaly_scores.map(compute_health_score, na_action="ignore").astype(float)
    return health, smooth_health_scores(health)


def bearing_alert_states(bearing_id, anomaly_scores, anomaly_flags):
    if bearing_id == PRIMARY_BEARING.id:
        _, smoothed = smoothed_health(anomaly_scores)
        return smoothed.map(classify_health_state, na_action="ignore")
    return anomaly_flags.map({True: "DEGRADING", False: "NORMAL"})


def add_health_indicators(measurements, bearing_id):
    """Apply the existing calibration to its original asset only."""
    frame = measurements.copy()
    if frame.empty:
        return frame
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], format="ISO8601")
    if bearing_id != PRIMARY_BEARING.id:
        for column in (
            "health_score", "health_state", "smoothed_health_score", "smoothed_health_state",
            "health_change_per_hour", "health_change_per_24h", "health_trend", "rul_hours",
            "predicted_end_timestamp",
        ):
            frame[column] = None
        frame["rul_available"] = False
        return frame

    health, smoothed = smoothed_health(frame.set_index("timestamp")["anomaly_score"])
    frame["health_score"] = health.to_numpy()
    frame["health_state"] = health.map(classify_health_state, na_action="ignore").to_numpy()
    frame["smoothed_health_score"] = smoothed.to_numpy()
    frame["smoothed_health_state"] = smoothed.map(classify_health_state, na_action="ignore").to_numpy()
    frame["health_change_per_hour"] = estimate_health_trend(smoothed).to_numpy()
    frame["health_change_per_24h"] = frame["health_change_per_hour"] * HOURS_PER_DAY
    frame["health_trend"] = frame["health_change_per_24h"].map(
        classify_health_trend, na_action="ignore"
    )
    estimates = estimate_rul(smoothed)
    for column in estimates:
        frame[column] = estimates[column].array
    return frame


def summarize_fleet(assets, measurements, active_alerts):
    histories = {}
    for row in measurements:
        histories.setdefault(row["bearing_id"], []).append(row)

    overview = []
    for asset in assets:
        bearing_id = asset["id"]
        history = histories.get(bearing_id, [])
        latest = {}
        if history:
            latest = add_health_indicators(pd.DataFrame(history), bearing_id).iloc[-1].to_dict()
        health = latest.get("smoothed_health_score")
        state = latest.get("smoothed_health_state")
        trend = latest.get("health_trend")
        score = latest.get("anomaly_score")
        flag = latest.get("anomaly_flag")
        state = state if pd.notna(state) else None
        trend = trend if pd.notna(trend) else None
        overview.append({
            **asset,
            "measurement_count": len(history),
            "latest_timestamp": latest["timestamp"].to_pydatetime() if history else None,
            "anomaly_score": float(score) if pd.notna(score) else None,
            "anomaly_flag": bool(flag) if pd.notna(flag) else None,
            "health_score": float(health) if pd.notna(health) else None,
            "health_state": state,
            "trend": trend,
            "active_alert_severity": active_alerts.get(bearing_id),
            "recommendation": recommend_maintenance(state, trend)["action"] if state else None,
        })
    return sorted(overview, key=fleet_priority)


def fleet_priority(asset):
    state = asset["health_state"]
    severity = asset["active_alert_severity"]
    flag = asset["anomaly_flag"]
    if severity == "CRITICAL" or state == "CRITICAL":
        urgency = 0
    elif severity == "WARNING" or state == "DEGRADING" or (state is None and flag is True):
        urgency = 1
    elif state == "NORMAL" or flag is False:
        urgency = 2
    else:
        urgency = 3
    health = asset["health_score"]
    return urgency, health if health is not None else float("inf"), asset["id"]

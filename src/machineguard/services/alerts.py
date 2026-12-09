from dataclasses import dataclass, replace

import pandas as pd

from machineguard.evaluation.predictive_metrics import (
    CRITICAL_STATES,
    WARNING_STATES,
    find_episode_confirmations,
)


@dataclass(frozen=True)
class Alert:
    severity: str
    started_at: pd.Timestamp
    ended_at: pd.Timestamp | None = None


def detect_alert_episodes(states: pd.Series) -> list[Alert]:
    """Derive alerts as of the last available smoothed state for one bearing."""
    warnings = set(find_episode_confirmations(states, WARNING_STATES))
    critical = set(find_episode_confirmations(states, CRITICAL_STATES))
    recoveries = set(find_episode_confirmations(states, frozenset({"NORMAL"})))
    alerts = []
    for timestamp in sorted(warnings | critical | recoveries):
        active = alerts[-1] if alerts and alerts[-1].ended_at is None else None
        if timestamp in recoveries:
            if active is not None:
                alerts[-1] = replace(active, ended_at=timestamp)
        elif active is None:
            severity = "CRITICAL" if timestamp in critical else "WARNING"
            alerts.append(Alert(severity, timestamp))
        elif active.severity == "WARNING" and timestamp in critical:
            alerts[-1] = replace(active, ended_at=timestamp)
            alerts.append(Alert("CRITICAL", timestamp))
    return alerts

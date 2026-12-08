from collections.abc import Mapping, Sequence
from math import isfinite


BASE_ACTIONS = {
    "NORMAL": ("CONTINUE MONITORING", "low"),
    "DEGRADING": ("SCHEDULE INSPECTION", "medium"),
    "CRITICAL": ("INSPECT WITHIN 24 HOURS", "high"),
}
RAPID_DECLINE_ACTIONS = {
    "DEGRADING": ("INSPECT WITHIN 24 HOURS", "high"),
    "CRITICAL": ("REPLACEMENT RECOMMENDED", "critical"),
}
VALID_TRENDS = frozenset({"STABLE", "DEGRADING", "RAPIDLY_DEGRADING"})
FEATURE_NAMES = {"rms": "RMS", "std": "standard deviation"}


def recommend_maintenance(
    health_state: str,
    degradation_trend: str | None,
    rul_hours: float | None = None,
    top_degradation_drivers: Sequence[Mapping] | None = None,
) -> dict[str, str]:
    """Use smoothed health and trend for the action, with optional supporting evidence."""
    if health_state not in BASE_ACTIONS:
        raise ValueError(f"Unknown health state {health_state!r}.")
    if degradation_trend is not None and degradation_trend not in VALID_TRENDS:
        raise ValueError(f"Unknown degradation trend {degradation_trend!r}.")

    action, severity = BASE_ACTIONS[health_state]
    if degradation_trend == "RAPIDLY_DEGRADING":
        action, severity = RAPID_DECLINE_ACTIONS.get(health_state, (action, severity))

    reason = [f"Smoothed health is {health_state}."]
    if degradation_trend is None:
        reason.append("The degradation trend is unavailable.")
    else:
        trend_label = degradation_trend.replace("_", " ")
        reason.append(f"The degradation trend is {trend_label}.")

    if rul_hours is not None and isfinite(rul_hours) and rul_hours >= 0:
        reason.append(
            f"Experimental RUL is {rul_hours:.1f} h to the critical health boundary."
        )

    features = []
    for driver in top_degradation_drivers or ():
        deviation = driver.get("deviation")
        if deviation is None or not isfinite(deviation):
            continue
        feature = driver["feature"]
        name = FEATURE_NAMES.get(feature, feature.replace("_", " "))
        features.append(f"{name} ({deviation:+.2f})")
        if len(features) == 2:
            break
    if features:
        reason.append(
            f"The largest scaled deviations from the healthy baseline were {' and '.join(features)}."
        )

    return {"action": action, "severity": severity, "reason": " ".join(reason)}

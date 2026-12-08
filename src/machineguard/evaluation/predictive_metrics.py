import pandas as pd


CONSECUTIVE_READINGS = 3
MAX_MEASUREMENT_GAP = pd.Timedelta(minutes=20)
WARNING_STATES = frozenset({"DEGRADING", "CRITICAL"})
CRITICAL_STATES = frozenset({"CRITICAL"})


def find_episode_confirmations(
    states: pd.Series,
    qualifying_states: frozenset[str],
    *,
    consecutive: int = CONSECUTIVE_READINGS,
    max_gap: pd.Timedelta = MAX_MEASUREMENT_GAP,
) -> list[pd.Timestamp]:
    """Return the first confirmation in each uninterrupted qualifying run."""
    index = states.index
    if not isinstance(index, pd.DatetimeIndex) or not (
        index.is_monotonic_increasing and index.is_unique
    ):
        raise ValueError("States require unique, ascending timestamps for one bearing.")
    if consecutive < 1 or max_gap <= pd.Timedelta(0):
        raise ValueError("Persistence requires a positive reading count and gap limit.")

    confirmations = []
    streak = 0
    previous = None
    for timestamp, qualifies in states.isin(qualifying_states).items():
        if not qualifies or (previous is not None and timestamp - previous > max_gap):
            streak = 0
        if qualifies:
            streak += 1
            if streak == consecutive:
                confirmations.append(timestamp)
        previous = timestamp
    return confirmations


def compute_lead_time(
    confirmation: pd.Timestamp | None, final_measurement: pd.Timestamp | None
) -> float | None:
    """Return elapsed hours from confirmation to the final recorded measurement."""
    if confirmation is None or final_measurement is None:
        return None
    return (final_measurement - confirmation).total_seconds() / 3600


def compute_detected_fraction(states: pd.Series, healthy_cutoff: pd.Timestamp) -> float | None:
    """Return the fraction of scored post-cutoff rows in a warning state."""
    scored = states.loc[states.index >= healthy_cutoff].dropna()
    if scored.empty:
        return None
    return float(scored.isin(WARNING_STATES).mean())


def evaluate_degradation(states: pd.DataFrame, *, healthy_cutoff: pd.Timestamp) -> dict:
    """Evaluate raw and operational health states for one historical bearing run."""
    raw_states = states["health_state"]
    smoothed_states = states["smoothed_health_state"]
    smoothed_warnings = find_episode_confirmations(smoothed_states, WARNING_STATES)
    raw_warnings = find_episode_confirmations(raw_states, WARNING_STATES)
    critical_episodes = find_episode_confirmations(smoothed_states, CRITICAL_STATES)

    first_warning = next((t for t in smoothed_warnings if t >= healthy_cutoff), None)
    first_raw_warning = next((t for t in raw_warnings if t >= healthy_cutoff), None)
    first_critical = next((t for t in critical_episodes if t >= healthy_cutoff), None)
    raw_warning_rows = (raw_states.index >= healthy_cutoff) & raw_states.isin(WARNING_STATES)
    first_raw_warning_row = next(iter(raw_states.index[raw_warning_rows]), None)
    final_measurement = states.index[-1] if len(states.index) else None
    delay_minutes = None
    if first_warning is not None and first_raw_warning is not None:
        delay_minutes = (first_warning - first_raw_warning).total_seconds() / 60

    return {
        "final_recorded_measurement_timestamp": final_measurement,
        "first_sustained_warning_timestamp": first_warning,
        "first_sustained_critical_timestamp": first_critical,
        "warning_lead_time_hours": compute_lead_time(first_warning, final_measurement),
        "critical_lead_time_hours": compute_lead_time(first_critical, final_measurement),
        "false_warning_episodes": sum(t < healthy_cutoff for t in smoothed_warnings),
        "total_warning_episodes": len(smoothed_warnings),
        "degraded_period_detected_fraction": compute_detected_fraction(
            smoothed_states, healthy_cutoff
        ),
        "raw_first_warning_observation_timestamp": first_raw_warning_row,
        "raw_first_warning_timestamp": first_raw_warning,
        "smoothed_first_warning_timestamp": first_warning,
        "smoothing_detection_delay_minutes": delay_minutes,
    }

import numpy as np
import pandas as pd

from machineguard.models.health import (
    CRITICAL_MAX_HEALTH_SCORE,
    NORMAL_MIN_HEALTH_SCORE,
)

RUL_WINDOW = pd.Timedelta(hours=12)
RUL_MIN_SPAN = RUL_WINDOW / 2
RUL_END_OF_LIFE_SCORE = CRITICAL_MAX_HEALTH_SCORE
RUL_MIN_R_SQUARED = 0.5


def _fit_crossing(times: pd.DatetimeIndex, scores: np.ndarray) -> float | None:
    span = times[-1] - times[0]
    if span < RUL_MIN_SPAN or times.nunique() < 3 or np.ptp(scores) == 0:
        return None

    elapsed = (times - times[-1]).total_seconds().to_numpy() / 3600
    centered_time = elapsed - elapsed.mean()
    centered_health = scores - scores.mean()
    time_variation = np.dot(centered_time, centered_time)
    covariance = np.dot(centered_time, centered_health)
    slope = covariance / time_variation
    r_squared = covariance**2 / (time_variation * np.dot(centered_health, centered_health))
    if slope >= 0 or r_squared < RUL_MIN_R_SQUARED:
        return None

    fitted_now = scores.mean() - slope * elapsed.mean()
    crossing_hours = (RUL_END_OF_LIFE_SCORE - fitted_now) / slope
    if 0 < crossing_hours <= span.total_seconds() / 3600:
        return float(crossing_hours)
    return None


def estimate_rul(smoothed_health_scores: pd.Series) -> pd.DataFrame:
    """Estimate time to the severe-health threshold from each available prefix."""
    index = smoothed_health_scores.index
    if not isinstance(index, pd.DatetimeIndex) or not index.is_monotonic_increasing:
        raise ValueError("Smoothed health scores require an ascending DatetimeIndex.")

    scores = smoothed_health_scores.to_numpy(dtype=float, na_value=np.nan)
    valid = np.isfinite(scores)
    times = index[valid]
    values = scores[valid]
    estimates = np.full(len(times), np.nan)

    if len(times):
        window_starts = times.searchsorted(times - RUL_WINDOW, side="right")
        breaks = np.r_[True, (times[1:] - times[:-1]) > RUL_MIN_SPAN]
        segment_starts = np.maximum.accumulate(
            np.where(breaks, np.arange(len(times)), 0)
        )
        for end, start in enumerate(np.maximum(window_starts, segment_starts)):
            if RUL_END_OF_LIFE_SCORE < values[end] < NORMAL_MIN_HEALTH_SCORE:
                crossing = _fit_crossing(times[start : end + 1], values[start : end + 1])
                if crossing is not None:
                    estimates[end] = crossing

    hours = np.full(len(scores), np.nan)
    hours[valid] = estimates
    return pd.DataFrame(
        {
            "rul_hours": hours,
            "predicted_end_timestamp": index + pd.to_timedelta(hours, unit="h"),
            "rul_available": np.isfinite(hours),
        },
        index=index,
    )

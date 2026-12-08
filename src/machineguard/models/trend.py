from math import isfinite

import numpy as np
import pandas as pd


TREND_WINDOW = pd.Timedelta(hours=24)
TREND_HALF_WINDOW = TREND_WINDOW / 2
HOURS_PER_DAY = 24

# IMS Set 1, Bearing 4 X-axis trailing rates, in health points per 24 hours.
DEGRADING_MAX_DAILY_CHANGE = -20.07654436304473  # Healthy training window, P10.
RAPIDLY_DEGRADING_MAX_DAILY_CHANGE = -47.02140286213708  # Post-cutoff, P2.5.


def estimate_health_trend(smoothed_health_scores: pd.Series) -> pd.Series:
    """Fit trailing slopes in health points per hour on ascending timestamps."""
    index = smoothed_health_scores.index
    if not isinstance(index, pd.DatetimeIndex) or not index.is_monotonic_increasing:
        raise ValueError("Smoothed health scores require an ascending DatetimeIndex.")

    scores = smoothed_health_scores.to_numpy(dtype=float, na_value=np.nan)
    valid = np.isfinite(scores)
    times = index[valid]
    values = scores[valid]
    slopes = np.full(len(times), np.nan)

    if len(times) >= 2:
        window_starts = times.searchsorted(times - TREND_WINDOW, side="right")
        breaks = np.r_[True, (times[1:] - times[:-1]) > TREND_HALF_WINDOW]
        segment_starts = np.maximum.accumulate(
            np.where(breaks, np.arange(len(times)), 0)
        )

        for end, start in enumerate(np.maximum(window_starts, segment_starts)):
            if times[end] - times[start] < TREND_HALF_WINDOW:
                continue

            sample_times = times[start : end + 1]
            elapsed = (sample_times - sample_times[0]).total_seconds().to_numpy() / 3600
            sample = values[start : end + 1]
            centered_elapsed = elapsed - elapsed.mean()
            # Subtracting the first score leaves the slope unchanged.
            slopes[end] = np.dot(centered_elapsed, sample - sample[0]) / np.dot(
                centered_elapsed, centered_elapsed
            )

    result = np.full(len(scores), np.nan)
    result[valid] = slopes
    return pd.Series(result, index=index, name="health_change_per_hour")


def classify_health_trend(health_change_per_24h: float) -> str:
    """Classify a finite fitted rate expressed in health points per 24 hours."""
    if not isfinite(health_change_per_24h):
        raise ValueError("Health change must be finite.")
    if health_change_per_24h <= RAPIDLY_DEGRADING_MAX_DAILY_CHANGE:
        return "RAPIDLY_DEGRADING"
    if health_change_per_24h <= DEGRADING_MAX_DAILY_CHANGE:
        return "DEGRADING"
    return "STABLE"

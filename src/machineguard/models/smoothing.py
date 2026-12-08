import pandas as pd


HEALTH_SMOOTHING_WINDOW = "45min"


def smooth_health_scores(health_scores: pd.Series) -> pd.Series:
    """Return a trailing median for a series indexed by ascending timestamps."""
    index = health_scores.index
    if not isinstance(index, pd.DatetimeIndex) or not index.is_monotonic_increasing:
        raise ValueError("Health scores require an ascending DatetimeIndex.")

    median = health_scores.rolling(
        HEALTH_SMOOTHING_WINDOW, min_periods=1, closed="right"
    ).median()
    return median.where(health_scores.notna())

from math import inf, nextafter
from unittest.mock import patch

import pandas as pd
import pytest

from machineguard.dashboard.data import load_measurements
from machineguard.models.health import DEGRADED_REFERENCE_SCORE, HEALTHY_REFERENCE_SCORE
from machineguard.models.trend import (
    DEGRADING_MAX_DAILY_CHANGE,
    HOURS_PER_DAY,
    RAPIDLY_DEGRADING_MAX_DAILY_CHANGE,
    classify_health_trend,
    estimate_health_trend,
)


def health_series(hours, scores):
    timestamps = pd.Timestamp("2003-11-17") + pd.to_timedelta(hours, unit="h")
    return pd.Series(scores, index=timestamps, dtype=float)


@pytest.mark.parametrize(
    ("hourly_rate", "expected"),
    [(0.0, "STABLE"), (-1.25, "DEGRADING"), (-2.5, "RAPIDLY_DEGRADING"), (0.5, "STABLE")],
)
def test_fits_health_trend_using_irregular_elapsed_times(hourly_rate, expected):
    hours = [0, 0.2, 3.75, 4, 9.5, 13]
    scores = health_series(hours, [80 + hour * hourly_rate for hour in hours])

    fitted = estimate_health_trend(scores).iloc[-1]

    assert fitted == pytest.approx(hourly_rate)
    assert classify_health_trend(fitted * HOURS_PER_DAY) == expected


@pytest.mark.parametrize(
    ("daily_change", "expected"),
    [
        (nextafter(DEGRADING_MAX_DAILY_CHANGE, inf), "STABLE"),
        (DEGRADING_MAX_DAILY_CHANGE, "DEGRADING"),
        (nextafter(RAPIDLY_DEGRADING_MAX_DAILY_CHANGE, inf), "DEGRADING"),
        (RAPIDLY_DEGRADING_MAX_DAILY_CHANGE, "RAPIDLY_DEGRADING"),
    ],
)
def test_trend_classification_boundaries(daily_change, expected):
    assert classify_health_trend(daily_change) == expected


@pytest.mark.parametrize(
    ("hours", "scores"),
    [([], []), ([0], [80]), ([0, 0, 0], [80, 60, 40]), ([0, 0.1, 0.2], [80, 60, 40])],
)
def test_trend_requires_distinct_times_and_sufficient_span(hours, scores):
    assert estimate_health_trend(health_series(hours, scores)).isna().all()


def test_trend_skips_missing_scores_and_leaves_the_current_missing_row_unscored():
    scores = health_series([0, 3, 6, 9, 12, 14], [80, None, 74, None, 68, None])
    fitted = estimate_health_trend(scores)

    assert fitted.isna().tolist() == [True, True, True, True, False, True]
    assert fitted.iloc[4] == pytest.approx(-1.0)


def test_trend_restarts_after_a_gap_longer_than_twelve_hours():
    scores = health_series([0, 6, 12, 25, 31, 37], [90, 90, 90, 80, 74, 68])
    fitted = estimate_health_trend(scores)

    assert fitted.isna().tolist() == [True, True, False, True, True, False]
    assert fitted.iloc[[2, 5]].tolist() == pytest.approx([0.0, -1.0])


def test_trend_excludes_readings_at_the_left_edge_of_the_window():
    scores = health_series([0, 6, 12, 18, 24], [100, 84, 78, 72, 66])

    assert estimate_health_trend(scores).iloc[-1] == pytest.approx(-1.0)


def test_trend_is_causal_even_with_duplicate_timestamps():
    scores = health_series([0, 6, 12, 12, 18, 24], [88, 82, 76, 35, 40, 42])
    full = estimate_health_trend(scores)

    assert full.iloc[2] == pytest.approx(-1.0)
    assert full.iloc[3] < full.iloc[2]
    for stop in range(1, len(scores)):
        pd.testing.assert_series_equal(full.iloc[:stop], estimate_health_trend(scores.iloc[:stop]))


def test_historical_dashboard_trend_uses_smoothed_health_and_daily_units():
    scores = [85 - i / 10 for i in range(77)] + [1.0]
    timestamps = pd.date_range("2003-11-17", periods=len(scores), freq="10min").tolist()
    timestamps[1] += pd.Timedelta(microseconds=500)
    health = pd.Series(scores, index=pd.DatetimeIndex(timestamps))
    reference_range = HEALTHY_REFERENCE_SCORE - DEGRADED_REFERENCE_SCORE
    rows = [
        {
            "timestamp": timestamp.isoformat(),
            "anomaly_score": DEGRADED_REFERENCE_SCORE + score * reference_range / 100,
            "anomaly_flag": score == 1,
        }
        for timestamp, score in health.items()
    ]

    with patch("machineguard.dashboard.data.httpx.get") as get:
        get.return_value.json.return_value = rows
        data = load_measurements()

    row = data.iloc[-1]
    smoothed = data.set_index("timestamp")["smoothed_health_score"]
    assert pd.isna(data.iloc[0]["health_trend"])
    assert row["health_state"] == "CRITICAL"
    assert row["smoothed_health_state"] == "NORMAL"
    assert row["health_change_per_hour"] == pytest.approx(estimate_health_trend(smoothed).iloc[-1])
    assert row["health_change_per_hour"] != pytest.approx(estimate_health_trend(health).iloc[-1])
    assert row["health_change_per_24h"] == pytest.approx(row["health_change_per_hour"] * 24)
    assert row["health_trend"] == "STABLE"

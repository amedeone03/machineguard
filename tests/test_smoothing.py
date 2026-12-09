from unittest.mock import patch

import pandas as pd
import pytest

from machineguard.dashboard.data import load_measurements
from machineguard.models.health import classify_health_state
from machineguard.models.smoothing import smooth_health_scores


def health_series(scores):
    timestamps = pd.date_range("2003-11-17", periods=len(scores), freq="10min")
    return pd.Series(scores, index=timestamps, dtype=float)


@pytest.mark.parametrize(("score", "state"), [(85.0, "NORMAL"), (2.0, "CRITICAL")])
def test_constant_health_series(score, state):
    scores = health_series([score] * 8)
    smoothed = smooth_health_scores(scores)

    pd.testing.assert_series_equal(smoothed, scores)
    assert smoothed.map(classify_health_state).tolist() == [state] * len(scores)


def test_smoothing_suppresses_an_isolated_low_score():
    scores = health_series([85, 85, 85, 85, 1, 85, 85])

    assert smooth_health_scores(scores).tolist() == [85] * len(scores)


def test_smoothing_detects_sustained_degradation():
    scores = health_series([85, 85, 85, 85, 85, 40, 35, 30, 25])
    smoothed = smooth_health_scores(scores)

    assert smoothed.iloc[5:].tolist() == [85, 85, 40, 35]
    assert smoothed.iloc[5:].map(classify_health_state).tolist() == [
        "NORMAL", "NORMAL", "DEGRADING", "DEGRADING"
    ]


def test_smoothing_uses_available_readings_at_startup():
    scores = health_series([80, 60, 90, 50])

    assert smooth_health_scores(scores).tolist() == [80, 70, 80, 70]


def test_adding_future_readings_does_not_change_previous_medians():
    scores = health_series([80, 70, 90, 60, 50, 0, 0, 0])

    for stop in range(1, len(scores)):
        pd.testing.assert_series_equal(
            smooth_health_scores(scores).iloc[:stop],
            smooth_health_scores(scores.iloc[:stop]),
        )


def test_smoothing_uses_elapsed_time_and_excludes_the_left_boundary():
    timestamps = pd.to_datetime([
        "2003-11-17 10:00:00",
        "2003-11-17 10:10:00",
        "2003-11-17 10:45:00",
        "2003-11-17 12:00:00",
    ])
    scores = pd.Series([80.0, 90.0, 30.0, 2.0], index=timestamps)

    assert smooth_health_scores(scores).tolist() == [80, 85, 60, 2]


def test_smoothing_skips_previous_missing_scores_and_keeps_current_row_missing():
    scores = health_series([None, 80, None, 60])
    smoothed = smooth_health_scores(scores)

    assert smoothed.isna().tolist() == [True, False, True, False]
    assert smoothed.dropna().tolist() == [80, 70]


def test_smoothing_rejects_reverse_chronological_order():
    with pytest.raises(ValueError, match="ascending DatetimeIndex"):
        smooth_health_scores(health_series([85, 2]).iloc[::-1])


def test_dashboard_derives_smoothed_state_without_replacing_raw_fields():
    anomaly_scores = [0.08175627882773678] * 4 + [-0.2135885175854283, None]
    timestamps = pd.date_range("2003-11-17", periods=len(anomaly_scores), freq="10min")
    measurements = [
        {"timestamp": timestamp.isoformat(), "anomaly_score": score, "anomaly_flag": flag}
        for timestamp, score, flag in zip(
            timestamps,
            anomaly_scores,
            [False] * 4 + [True, None],
            strict=True,
        )
    ]

    with patch("machineguard.dashboard.data.httpx.get") as get:
        get.return_value.json.return_value = measurements
        data = load_measurements()

    spike = data.iloc[4]
    assert spike["anomaly_score"] == anomaly_scores[4]
    assert spike["anomaly_flag"]
    assert spike["health_score"] == pytest.approx(1.85279, abs=1e-5)
    assert spike["health_state"] == "CRITICAL"
    assert spike["smoothed_health_score"] == pytest.approx(85.09094)
    assert spike["smoothed_health_state"] == "NORMAL"
    assert pd.isna(data.iloc[-1]["smoothed_health_score"])
    assert pd.isna(data.iloc[-1]["smoothed_health_state"])

from unittest.mock import patch

import pandas as pd
import pytest

from machineguard.dashboard.data import load_measurements
from machineguard.evaluation.rul_metrics import (
    evaluate_rul_history,
    summarize_rul_history,
)
from machineguard.models.health import DEGRADED_REFERENCE_SCORE, HEALTHY_REFERENCE_SCORE
from machineguard.models.rul import RUL_END_OF_LIFE_SCORE, estimate_rul


def health_series(hours, offsets):
    timestamps = pd.Timestamp("2003-11-17") + pd.to_timedelta(hours, unit="h")
    return pd.Series(offsets, index=timestamps, dtype=float) + RUL_END_OF_LIFE_SCORE


def test_steep_linear_decline_predicts_the_known_crossing_on_irregular_times():
    scores = health_series([0, 0.5, 2, 4.5, 6], [20, 19, 16, 11, 8])
    prediction = estimate_rul(scores).iloc[-1]

    assert prediction["rul_available"]
    assert prediction["rul_hours"] == pytest.approx(4.0)
    assert prediction["predicted_end_timestamp"] == scores.index[0] + pd.Timedelta(hours=10)


@pytest.mark.parametrize(
    "offsets",
    [
        pytest.param([12.1] * 4, id="flat"),
        pytest.param([4, 8, 12, 16], id="improving"),
        pytest.param([20, 2, 22, 8], id="noisy"),
        pytest.param([20, 12, 4, 0], id="at_threshold"),
        pytest.param([20, 12, 4, -1], id="below_threshold"),
        pytest.param([20, 19, 18, 17], id="crossing_beyond_observed_span"),
        pytest.param([80, 72, 64, 56], id="still_normal"),
    ],
)
def test_unsuitable_trajectories_do_not_return_a_crossing(offsets):
    prediction = estimate_rul(health_series([0, 2, 4, 6], offsets)).iloc[-1]

    assert not prediction["rul_available"]
    assert pd.isna(prediction["rul_hours"])
    assert pd.isna(prediction["predicted_end_timestamp"])


@pytest.mark.parametrize("hours", [[0, 6], [0, 2, 4], [0, 0, 6]])
def test_rul_requires_three_distinct_readings_and_six_hours(hours):
    scores = health_series(hours, [20 - 2 * t for t in hours])

    assert not estimate_rul(scores)["rul_available"].any()


def test_rul_uses_available_history_but_leaves_missing_current_reading_unavailable():
    scores = health_series([0, 2, 3, 5, 6, 7], [20, 16, None, 10, 8, None])
    predictions = estimate_rul(scores)

    assert predictions["rul_available"].tolist() == [False, False, False, False, True, False]
    assert predictions["rul_hours"].iloc[4] == pytest.approx(4)


def test_rul_restarts_after_a_long_sampling_gap():
    scores = health_series([0, 3, 6, 13, 16, 19], [20, 14, 8, 20, 14, 8])

    assert estimate_rul(scores)["rul_available"].tolist() == [
        False, False, True, False, False, True
    ]


def test_rul_forecasts_are_identical_with_or_without_future_rows():
    scores = health_series([0, 2, 4, 6, 6, 8, 10, 12], [20, 16, 12, 8, 28, 4, 0, -1])
    forecast = estimate_rul(scores)

    assert forecast["rul_hours"].iloc[3] == pytest.approx(4)
    for stop in range(1, len(scores)):
        pd.testing.assert_frame_equal(forecast.iloc[:stop], estimate_rul(scores.iloc[:stop]))


def test_rul_evaluation_uses_final_timestamp_only_for_actuals_and_metrics():
    scores = health_series([0, 2, 4, 6, 8, 20], [20, 16, 12, 8, 4, -1])
    predictions = estimate_rul(scores)
    history = evaluate_rul_history(predictions)
    report = summarize_rul_history(history)

    assert history["actual_remaining_hours"].iloc[3] == 14
    assert history["signed_error_hours"].iloc[3] == pytest.approx(-10)
    assert history["absolute_error_hours"].iloc[3] == pytest.approx(10)
    assert report["first_available_timestamp"] == scores.index[3]
    assert report["coverage"] == pytest.approx(2 / 6)
    assert report["mae_hours"] == pytest.approx(10)
    assert report["median_absolute_error_hours"] == pytest.approx(10)
    assert report["signed_bias_hours"] == pytest.approx(-10)
    assert report["final_rul_hours"] is None
    assert report["final_recorded_measurement_timestamp"] == scores.index[-1]


def test_evaluation_reports_no_errors_when_no_predictions_exist():
    history = evaluate_rul_history(estimate_rul(health_series([0, 2, 4, 6], [20] * 4)))
    report = summarize_rul_history(history)

    assert report["coverage"] == 0
    assert report["first_available_timestamp"] is None
    assert report["mae_hours"] is None
    assert report["median_absolute_error_hours"] is None
    assert report["signed_bias_hours"] is None


def test_dashboard_loads_rul_columns_from_smoothed_health():
    health = health_series([0, 2, 4, 6], [20, 16, 12, 8])
    reference_range = HEALTHY_REFERENCE_SCORE - DEGRADED_REFERENCE_SCORE
    rows = [
        {
            "timestamp": timestamp.isoformat(),
            "anomaly_score": DEGRADED_REFERENCE_SCORE + score * reference_range / 100,
            "anomaly_flag": True,
        }
        for timestamp, score in health.items()
    ]

    with patch("machineguard.dashboard.data.httpx.get") as get:
        get.return_value.json.return_value = rows
        data = load_measurements()

    assert data["rul_available"].tolist() == [False, False, False, True]
    assert data.iloc[-1]["rul_hours"] == pytest.approx(4)
    assert data.iloc[-1]["predicted_end_timestamp"] == health.index[0] + pd.Timedelta(hours=10)

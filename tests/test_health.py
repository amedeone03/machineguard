from math import inf, nextafter
from unittest.mock import patch

import pandas as pd
import pytest

from machineguard.dashboard.data import load_measurements
from machineguard.models.health import (
    CRITICAL_MAX_HEALTH_SCORE,
    DEGRADED_REFERENCE_SCORE,
    HEALTHY_REFERENCE_SCORE,
    NORMAL_MIN_HEALTH_SCORE,
    classify_health_state,
    compute_health_score,
)


@pytest.mark.parametrize(
    ("anomaly_score", "expected"),
    [
        pytest.param(0.08175627882773678, 85.09094, id="healthy_median"),
        pytest.param(-0.06108184766069839, 44.83432, id="anomaly_threshold"),
        pytest.param(-0.2135885175854283, 1.85279, id="final_measurement"),
    ],
)
def test_health_score_interpolates_observed_scores(anomaly_score, expected):
    assert compute_health_score(anomaly_score) == pytest.approx(expected, abs=1e-5)


@pytest.mark.parametrize(
    ("anomaly_score", "expected"),
    [
        (DEGRADED_REFERENCE_SCORE - 0.1, 0.0),
        (DEGRADED_REFERENCE_SCORE, 0.0),
        (HEALTHY_REFERENCE_SCORE, 100.0),
        (HEALTHY_REFERENCE_SCORE + 0.1, 100.0),
    ],
)
def test_health_score_clamps_at_references(anomaly_score, expected):
    assert compute_health_score(anomaly_score) == expected


def test_health_score_is_monotonic():
    anomaly_scores = [i / 1000 for i in range(-400, 301)]
    health_scores = [compute_health_score(score) for score in anomaly_scores]

    assert health_scores == sorted(health_scores)


def test_health_score_rejects_nan():
    with pytest.raises(ValueError, match="NaN"):
        compute_health_score(float("nan"))


@pytest.mark.parametrize(
    ("health_score", "expected"),
    [
        pytest.param(85.09, "NORMAL", id="healthy"),
        pytest.param(NORMAL_MIN_HEALTH_SCORE, "NORMAL", id="normal_boundary"),
        pytest.param(
            nextafter(NORMAL_MIN_HEALTH_SCORE, -inf), "DEGRADING", id="below_normal"
        ),
        pytest.param(30.0, "DEGRADING", id="degrading"),
        pytest.param(
            nextafter(CRITICAL_MAX_HEALTH_SCORE, inf), "DEGRADING", id="above_critical"
        ),
        pytest.param(CRITICAL_MAX_HEALTH_SCORE, "CRITICAL", id="critical_boundary"),
        pytest.param(1.85, "CRITICAL", id="severely_degraded"),
        pytest.param(0.0, "CRITICAL", id="minimum"),
        pytest.param(100.0, "NORMAL", id="maximum"),
    ],
)
def test_classify_health_state(health_score, expected):
    assert classify_health_state(health_score) == expected


@pytest.mark.parametrize("health_score", [-1.0, 101.0, float("nan")])
def test_classify_health_state_rejects_invalid_scores(health_score):
    with pytest.raises(ValueError, match="between 0 and 100"):
        classify_health_state(health_score)


@pytest.mark.parametrize(
    ("anomaly_score", "expected"),
    [
        pytest.param(0.08175627882773678, "NORMAL", id="healthy_observation"),
        pytest.param(-0.06108184766069839, "DEGRADING", id="anomaly_threshold"),
        pytest.param(-0.2135885175854283, "CRITICAL", id="final_observation"),
    ],
)
def test_classify_historical_scores(anomaly_score, expected):
    assert classify_health_state(compute_health_score(anomaly_score)) == expected


def test_historical_health_scores_preserve_missing_values():
    measurements = [
        {
            "timestamp": "2003-11-25T23:29:56",
            "anomaly_score": -0.2135885175854283,
            "anomaly_flag": True,
        },
        {
            "timestamp": "2003-11-25T23:39:56",
            "anomaly_score": None,
            "anomaly_flag": None,
        },
    ]

    with patch("machineguard.dashboard.data.httpx.get") as get:
        get.return_value.json.return_value = measurements
        data = load_measurements()

    assert data.loc[0, "anomaly_score"] == measurements[0]["anomaly_score"]
    assert data.loc[0, "anomaly_flag"] == measurements[0]["anomaly_flag"]
    assert data.loc[0, "health_score"] == pytest.approx(1.85279, abs=1e-5)
    assert data.loc[0, "health_state"] == "CRITICAL"
    assert pd.isna(data.loc[1, "anomaly_score"])
    assert pd.isna(data.loc[1, "anomaly_flag"])
    assert pd.isna(data.loc[1, "health_score"])
    assert pd.isna(data.loc[1, "health_state"])

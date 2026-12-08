from unittest.mock import patch

import pandas as pd
import pytest

from machineguard.dashboard.data import load_measurements
from machineguard.models.health import (
    DEGRADED_REFERENCE_SCORE,
    HEALTHY_REFERENCE_SCORE,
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
    assert pd.isna(data.loc[1, "anomaly_score"])
    assert pd.isna(data.loc[1, "anomaly_flag"])
    assert pd.isna(data.loc[1, "health_score"])

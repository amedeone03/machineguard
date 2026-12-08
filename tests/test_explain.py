from pathlib import Path

import pandas as pd
import pytest

from machineguard.models.explain import (
    build_healthy_feature_baseline,
    compute_feature_deviations,
    load_healthy_feature_baseline,
    rank_degradation_drivers,
)
from machineguard.models.train import ML_FEATURES


FEATURE_CSV = Path(__file__).resolve().parents[1] / "data/processed/ims_set1_bearing4_x_features.csv"


def reference_data(values):
    timestamps = pd.date_range("2003-11-14", periods=len(values), freq="10min")
    return pd.DataFrame({"timestamp": timestamps, **{feature: values for feature in ML_FEATURES}})


@pytest.mark.parametrize(
    ("value", "expected", "direction"),
    [(10.0, 0.0, "at"), (30.0, 10.0, "above"), (0.0, -5.0, "below")],
)
def test_deviation_is_signed_relative_to_healthy_center(value, expected, direction):
    baseline = {"rms": {"center": 10.0, "scale": 2.0}}
    rms = compute_feature_deviations({"rms": value}, baseline)[0]

    assert rms["feature"] == "rms"
    assert rms["deviation"] == pytest.approx(expected)
    assert rms["direction"] == direction


def test_ranking_uses_absolute_magnitude_then_feature_name():
    deviations = [
        {"feature": "std", "deviation": 3.0},
        {"feature": "peak", "deviation": 1.0},
        {"feature": "rms", "deviation": -3.0},
        {"feature": "kurtosis", "deviation": -4.0},
        {"feature": "dominant_frequency", "deviation": None},
    ]

    ranked = rank_degradation_drivers(deviations)
    assert [row["feature"] for row in ranked] == ["kurtosis", "rms", "std", "peak"]
    assert rank_degradation_drivers(list(reversed(deviations))) == ranked


@pytest.mark.parametrize("values", [[10.0] * 5, [10 - 1e-10, 10, 10 + 1e-10]])
def test_tiny_healthy_spread_returns_raw_difference_without_standardized_rank(values):
    baseline = build_healthy_feature_baseline(reference_data(values))
    rms = compute_feature_deviations({"rms": 12.0}, baseline)[0]

    assert baseline["rms"]["scale"] is None
    assert rms["difference"] == pytest.approx(2.0)
    assert rms["direction"] == "above"
    assert rms["deviation"] is None
    assert rank_degradation_drivers([rms]) == []


def test_scaled_iqr_is_used_when_mad_is_zero_and_iqr_has_spread():
    baseline = build_healthy_feature_baseline(reference_data([1, 1, 1, 1, 2, 3]))

    assert baseline["rms"]["center"] == 1
    assert baseline["rms"]["scale"] == pytest.approx(0.75 / 1.349)
    assert baseline["rms"]["scale_method"] == "iqr"


@pytest.mark.parametrize("features", [{}, {"rms": None}, {"rms": float("nan")}])
def test_missing_current_value_has_no_deviation_or_direction(features):
    rms = compute_feature_deviations(features, {"rms": {"center": 10, "scale": 2}})[0]

    assert rms["healthy_reference"] == 10
    assert rms["value"] is None
    assert rms["deviation"] is None
    assert rms["direction"] is None


def test_baseline_ignores_missing_values_and_excludes_rows_at_or_after_training_cutoff():
    observations = reference_data([8, None, 10, 12, 1000, 2000])
    observations.loc[4:, "timestamp"] = pd.to_datetime(["2003-11-15", "2003-11-16"])
    observations["peak"] = float("nan")
    baseline = build_healthy_feature_baseline(observations)

    assert baseline["rms"]["center"] == 10
    assert baseline["rms"]["scale"] == pytest.approx(2 * 1.4826)
    assert baseline["peak"]["center"] is None
    deviations = compute_feature_deviations({"peak": 5.0}, baseline)
    peak = next(row for row in deviations if row["feature"] == "peak")
    assert peak["value"] == 5
    assert peak["difference"] is None
    assert peak["deviation"] is None


def test_packaged_reference_matches_all_features_in_the_healthy_training_window():
    observations = pd.read_csv(FEATURE_CSV)
    baseline = load_healthy_feature_baseline()
    expected = build_healthy_feature_baseline(observations)

    assert list(baseline) == ML_FEATURES
    for feature in ML_FEATURES:
        assert baseline[feature]["scale_method"] == expected[feature]["scale_method"]
        assert baseline[feature]["center"] == pytest.approx(expected[feature]["center"])
        if expected[feature]["scale"] is None:
            assert baseline[feature]["scale"] is None
        else:
            assert baseline[feature]["scale"] == pytest.approx(expected[feature]["scale"])
    assert [row["feature"] for row in compute_feature_deviations({}, baseline)] == ML_FEATURES


def test_healthy_observation_has_smaller_deviations_than_final_observation():
    observations = pd.read_csv(FEATURE_CSV).set_index("timestamp")
    baseline = load_healthy_feature_baseline()
    healthy = rank_degradation_drivers(
        compute_feature_deviations(observations.loc["2003-10-31 02:49:46"], baseline)
    )
    final = rank_degradation_drivers(compute_feature_deviations(observations.iloc[-1], baseline))

    assert max(abs(row["deviation"]) for row in healthy) < 2
    assert [row["feature"] for row in final[:3]] == ["spectral_energy", "rms", "std"]
    assert all(row["deviation"] > 30 for row in final[:3])

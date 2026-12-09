import io
import json
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from machineguard.benchmark.models import (
    make_candidates,
    score_healthy_training,
    score_unseen,
)
from machineguard.benchmark.run import benchmark_models, evaluate_flags, main
from machineguard.models.train import (
    HEALTHY_THRESHOLD_PERCENTILE,
    HEALTHY_TRAIN_END,
    ML_FEATURES,
    train_isolation_forest,
)


@pytest.fixture
def feature_history():
    random = np.random.default_rng(42)
    index = pd.date_range(end=HEALTHY_TRAIN_END, periods=81, freq="10min").append(
        pd.date_range(start=HEALTHY_TRAIN_END + pd.Timedelta(minutes=10), periods=12, freq="10min")
    )
    values = random.normal(0, 1, (len(index), len(ML_FEATURES)))
    values[index >= HEALTHY_TRAIN_END] += 5
    return pd.DataFrame(values, index=index.rename("timestamp"), columns=ML_FEATURES)


@pytest.mark.parametrize("name", ["Isolation Forest", "One-Class SVM", "LOF"])
def test_common_interface_scores_each_observation_higher_for_healthy_inputs(name):
    healthy = np.random.default_rng(2).normal(0, 1, (100, len(ML_FEATURES)))
    estimator = make_candidates()[name].fit(healthy)

    assert score_healthy_training(estimator, healthy).shape == (100,)
    holdout = np.array([[0.1] * len(ML_FEATURES), [9.0] * len(ML_FEATURES)])
    scores = score_unseen(estimator, holdout)
    assert scores.shape == (2,)
    assert np.isfinite(scores).all()
    assert scores[0] > scores[1]


def test_lof_uses_training_factors_and_novelty_scores_on_separate_inputs():
    healthy = np.random.default_rng(3).normal(0, 1, (100, len(ML_FEATURES)))
    estimator = make_candidates()["LOF"].fit(healthy)
    holdout = np.full((2, len(ML_FEATURES)), 8.0)
    expected = estimator.score_samples(holdout)

    assert estimator.novelty is True
    with patch.object(estimator, "score_samples", wraps=estimator.score_samples) as novelty:
        np.testing.assert_array_equal(
            score_healthy_training(estimator, healthy), estimator.negative_outlier_factor_
        )
        novelty.assert_not_called()
        np.testing.assert_array_equal(score_unseen(estimator, holdout), expected)
        novelty.assert_called_once_with(holdout)


def test_changing_future_data_does_not_change_fitted_baseline_or_threshold(feature_history):
    changed = feature_history.copy()
    changed.loc[changed.index >= HEALTHY_TRAIN_END, ML_FEATURES] += 150
    training = feature_history.loc[feature_history.index < HEALTHY_TRAIN_END, ML_FEATURES]
    expected_scaled = StandardScaler().fit_transform(training)

    for (result, blob), (future_result, future_blob) in zip(
        benchmark_models(feature_history), benchmark_models(changed), strict=True
    ):
        original = joblib.load(io.BytesIO(blob))
        future = joblib.load(io.BytesIO(future_blob))
        np.testing.assert_allclose(original["scaler"].mean_, training.mean())
        np.testing.assert_array_equal(original["scaler"].mean_, future["scaler"].mean_)
        assert original["scaler"].n_samples_seen_ == len(training)
        expected = score_healthy_training(original["estimator"], expected_scaled)
        np.testing.assert_array_equal(expected, score_healthy_training(future["estimator"], expected_scaled))
        assert result["healthy_threshold"] == np.percentile(expected, HEALTHY_THRESHOLD_PERCENTILE)
        assert result["healthy_threshold"] == future_result["healthy_threshold"]


def test_isolation_forest_matches_serving_training_and_seed(feature_history, tmp_path):
    csv = tmp_path / "features.csv"
    feature_history.to_csv(csv)
    from_csv = pd.read_csv(csv, parse_dates=["timestamp"]).set_index("timestamp")
    serving, scaler, threshold = train_isolation_forest(csv)
    report, artifact = next(benchmark_models(from_csv))
    candidate = joblib.load(io.BytesIO(artifact))

    assert serving.n_estimators == 200 and serving.random_state == 42
    assert serving.contamination == "auto"
    assert report["parameters"] == serving.get_params()
    assert report["healthy_threshold"] == threshold
    all_features = from_csv[ML_FEATURES]
    np.testing.assert_array_equal(
        candidate["estimator"].decision_function(candidate["scaler"].transform(all_features)),
        serving.decision_function(scaler.transform(all_features)),
    )


def test_flag_metrics_use_existing_confirmation_gap_and_cutoff_rules():
    index = HEALTHY_TRAIN_END + pd.to_timedelta([-40, -30, -20, -10, 0, 10, 31, 41, 51, 61], unit="min")
    flags = pd.Series([True, True, True, False, True, True, True, True, True, False], index=index)
    result = evaluate_flags(flags)

    assert result["first_sustained_warning_timestamp"] == index[8].isoformat()
    assert result["warning_lead_time_hours"] == pytest.approx(10 / 60)
    assert result["false_warning_episodes"] == 1
    assert result["total_warning_episodes"] == 2
    assert result["degraded_period_detected_fraction"] == pytest.approx(5 / 6)
    assert result["flag_transitions"] == 3


def test_cli_prints_comparison_and_writes_json_without_tracking(feature_history, tmp_path, capsys):
    csv, output = tmp_path / "features.csv", tmp_path / "benchmark.json"
    feature_history.to_csv(csv)
    with patch("machineguard.benchmark.run.mlflow.set_experiment") as set_experiment:
        main(["--csv", str(csv), "--output-json", str(output), "--no-mlflow"])
    set_experiment.assert_not_called()
    table = capsys.readouterr().out
    report = json.loads(output.read_text())

    assert all(name in table for name in ("Isolation Forest", "One-Class SVM", "LOF"))
    assert report["metadata"]["healthy_rows"] == 80
    assert report["metadata"]["measurements"] == len(feature_history)
    assert [row["model"] for row in report["results"]] == list(make_candidates())
    assert all(row["serialized_bundle_bytes"] > 0 for row in report["results"])

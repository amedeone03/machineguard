import os
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pandas as pd
import psycopg
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from machineguard.api.main import app
from machineguard.data.prepare_fleet import (
    extract_fleet_features,
    score_features,
    store_bearing_measurements,
)
from machineguard.features.extraction import extract_snapshot_features
from machineguard.models.health import classify_health_state, compute_health_score
from machineguard.models.smoothing import smooth_health_scores
from machineguard.models.train import ML_FEATURES, fit_isolation_forest
from machineguard.services.alerts import detect_alert_episodes
from machineguard.services.fleet import (
    BEARINGS,
    PRIMARY_BEARING,
    add_health_indicators,
    bearing_alert_states,
    summarize_fleet,
)

ROOT = Path(__file__).resolve().parents[1]


def test_catalog_preserves_bearing_four_id_and_maps_the_four_x_channels():
    assert [(b.name, b.channel_index) for b in sorted(BEARINGS.values(), key=lambda b: b.name)] == [
        ("Bearing 1", 0), ("Bearing 2", 2), ("Bearing 3", 4), ("Bearing 4", 6),
    ]
    assert PRIMARY_BEARING.id == 1
    assert {b.axis for b in BEARINGS.values()} == {"X"}


def test_fleet_extraction_matches_the_existing_channel_pipeline(tmp_path):
    path = tmp_path / "2003.10.22.12.06.24"
    np.savetxt(path, np.random.default_rng(42).normal(size=(128, 8)), delimiter="\t")
    actual = extract_fleet_features(tmp_path, list(BEARINGS.values()))
    for bearing in BEARINGS.values():
        assert actual[bearing.id].iloc[0].to_dict() == extract_snapshot_features(path, bearing.channel_index)


def test_bearing_models_and_scalers_fit_independent_healthy_histories():
    random = np.random.default_rng(42)
    a = pd.DataFrame(random.normal(size=(51, 7)), columns=ML_FEATURES)
    a["timestamp"] = pd.date_range(end="2003-11-15", periods=len(a), freq="10min")
    b = a.copy()
    b[ML_FEATURES] += 100
    first = fit_isolation_forest(a)
    other = fit_isolation_forest(b)
    assert first[0] is not other[0] and first[1] is not other[1]
    np.testing.assert_allclose(first[1].mean_, a.iloc[:-1][ML_FEATURES].mean())
    np.testing.assert_allclose(other[1].mean_, b.iloc[:-1][ML_FEATURES].mean())
    crossed = score_features(b, first)
    own = score_features(b, other)
    assert crossed["anomaly_flag"].sum() > own["anomaly_flag"].sum()


def test_primary_keeps_existing_operational_health_and_other_bearings_use_warning_only():
    timestamps = pd.date_range("2003-11-17", periods=4, freq="10min")
    frame = pd.DataFrame({"timestamp": timestamps, "anomaly_score": [-0.22] * 4, "anomaly_flag": [True] * 4})
    indexed = frame.set_index("timestamp")
    expected = smooth_health_scores(indexed.anomaly_score.map(compute_health_score))
    primary = add_health_indicators(frame, PRIMARY_BEARING.id)
    assert primary.smoothed_health_score.tolist() == expected.tolist()
    assert primary.smoothed_health_state.tolist() == expected.map(classify_health_state).tolist()
    secondary = add_health_indicators(frame, 2)
    assert secondary.smoothed_health_score.isna().all()
    assert secondary.health_trend.isna().all()
    assert not secondary.rul_available.any()
    states = bearing_alert_states(2, indexed.anomaly_score, indexed.anomaly_flag)
    assert detect_alert_episodes(states.iloc[:2]) == []
    assert [alert.severity for alert in detect_alert_episodes(states)] == ["WARNING"]


def test_summary_is_deterministic_and_orders_by_operational_urgency():
    assets = [{"id": bearing.id, "name": bearing.name} for bearing in BEARINGS.values()]
    data = [
        {"bearing_id": bearing_id, "timestamp": pd.Timestamp("2003-11-17"),
         "anomaly_score": score, "anomaly_flag": flag}
        for bearing_id, score, flag in [(1, -0.22, True), (2, 0.02, False), (3, -0.3, True)]
    ]
    alerts = {2: "WARNING"}
    rows = summarize_fleet(assets, data, alerts)
    assert rows == summarize_fleet(list(reversed(assets)), data, alerts)
    assert [row["id"] for row in rows] == [1, 2, 3, 4]
    assert rows[0]["health_state"] == "CRITICAL"
    assert rows[0]["recommendation"] == "INSPECT WITHIN 24 HOURS"
    assert rows[1]["health_score"] is None and rows[1]["trend"] is None
    assert rows[-1]["latest_timestamp"] is None and rows[-1]["measurement_count"] == 0


def test_api_keeps_measurement_response_shape_and_filters_history_and_alerts():
    connection = MagicMock()
    cursor = connection.__enter__.return_value.cursor.return_value.__enter__.return_value
    measurement = {"timestamp": "2003-11-17T00:00:00", "anomaly_score": -0.2,
                   "anomaly_flag": True, **dict.fromkeys(ML_FEATURES)}
    cursor.description = [SimpleNamespace(name=column) for column in measurement]
    cursor.fetchall.return_value = [tuple(measurement.values())]
    with patch("machineguard.api.main.get_connection", return_value=connection), patch(
        "machineguard.api.main.list_recent_alerts", return_value=[]
    ) as alert_lookup:
        client = TestClient(app)
        assert client.get("/measurements").json() == [measurement]
        assert cursor.execute.call_args.args[1] == (1,)
        assert client.get("/measurements?bearing_id=4").status_code == 200
        query, parameters = cursor.execute.call_args.args
        assert "WHERE bearing_id = %s" in query and parameters == (4,)
        assert client.get("/alerts?bearing_id=4").json() == []
        alert_lookup.assert_called_once_with(4)


def test_api_fleet_summary_exposes_calibration_and_channel_metadata():
    connection = MagicMock()
    cursor = connection.__enter__.return_value.cursor.return_value.__enter__.return_value
    cursor.fetchall.side_effect = [
        [{"id": 4, "name": "Bearing 3", "experiment": "IMS Set 1", "channel": "X-axis"}],
        [{"bearing_id": 4, "timestamp": pd.Timestamp("2003-11-17"),
          "anomaly_score": -0.2, "anomaly_flag": True}],
        [{"bearing_id": 4, "severity": "WARNING"}],
    ]
    cursor.fetchone.return_value = {"ready": True}
    with patch("machineguard.api.main.get_connection", return_value=connection):
        response = TestClient(app).get("/bearings")
    row, = response.json()
    assert row["channel_index"] == 4 and row["axis"] == "X"
    assert row["health_state"] is None and row["recommendation"] is None
    assert row["active_alert_severity"] == "WARNING"


def test_live_prediction_cannot_apply_bearing_four_model_to_another_bearing():
    payload = {feature: 1 for feature in ML_FEATURES} | {"bearing_id": 4}
    with patch("machineguard.api.main.get_inference_pipeline") as serving_model:
        assert TestClient(app).post("/predict", json=payload).status_code == 422
        serving_model.assert_not_called()


def test_dashboard_switching_bearings_resets_replay_and_hides_future_alerts():
    assets = [{"id": b.id, "name": b.name, "axis": b.axis} for b in [BEARINGS[1], BEARINGS[2]]]
    def history(bearing_id):
        timestamps = pd.date_range("2003-11-17", periods=4, freq="10min")
        return [{"timestamp": t.isoformat(), "anomaly_score": -0.22, "anomaly_flag": True,
                 **{feature: float(bearing_id) for feature in ML_FEATURES}} for t in timestamps]

    def api_response(url, params=None, **_):
        endpoint = url.rsplit("/", 1)[-1]
        bearing_id = (params or {}).get("bearing_id", 1)
        payload = {
            "bearings": summarize_fleet(assets, [
                {**row, "bearing_id": i} for i in (1, 2) for row in history(i)
            ], {}),
            "measurements": history(bearing_id), "alerts": [], "health": {"status": "ok"},
        }
        response = Mock()
        response.json.return_value = payload[endpoint]
        return response

    with patch("httpx.get", side_effect=api_response) as get:
        dashboard = AppTest.from_file(ROOT / "src/machineguard/dashboard/app.py").run()
        dashboard.sidebar.toggle[0].set_value(True).run()
        dashboard.number_input(key="replay_target").set_value(4)
        next(button for button in dashboard.button if button.label == "Jump").click().run()
        table = next(x.value for x in dashboard.dataframe if "Severity" in x.value.columns)
        assert table["Severity"].tolist() == ["CRITICAL"]
        get.reset_mock()
        dashboard.sidebar.selectbox(key="selected_bearing_id").set_value(2).run()
        assert not dashboard.exception
        assert dashboard.session_state.replay_bearing_id == 2
        assert dashboard.session_state.replay_state.cursor == 0
        assert dashboard.dataframe[-1].value["rms"].tolist() == [2.0]
        assert any("No alerts have been confirmed" in item.value for item in dashboard.caption)
        assert get.call_count == 1 and get.call_args.kwargs["params"] == {"bearing_id": 2}


def test_shared_timestamps_are_unique_per_bearing_in_postgres():
    dsn = os.getenv("MACHINEGUARD_TEST_DATABASE_URL")
    if not dsn:
        pytest.skip("Set MACHINEGUARD_TEST_DATABASE_URL to verify PostgreSQL constraints.")
    with psycopg.connect(dsn) as connection:
        schema = (ROOT / "src/machineguard/database/schema.sql").read_text()
        connection.execute(schema.replace("CREATE TABLE", "CREATE TEMP TABLE"))

        @contextmanager
        def temp_connection():
            yield connection

        rows = pd.DataFrame([{"timestamp": pd.Timestamp("2003-11-17"), "anomaly_score": -0.2,
                              "anomaly_flag": True, **dict.fromkeys(ML_FEATURES, 1.0)}])
        with patch("machineguard.data.prepare_fleet.get_connection", temp_connection):
            assert store_bearing_measurements(BEARINGS[1], rows) == 1
            assert store_bearing_measurements(BEARINGS[2], rows) == 1
            assert store_bearing_measurements(BEARINGS[2], rows) == 0
        assert connection.execute("SELECT count(*) FROM measurements").fetchone() == (2,)

from dataclasses import replace
from datetime import date
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd
import pyarrow as pa
import pytest
from streamlit.testing.v1 import AppTest

from machineguard.dashboard.data import load_measurements
from machineguard.dashboard.replay import ReplayState, visible_measurements
from machineguard.models.health import DEGRADED_REFERENCE_SCORE, HEALTHY_REFERENCE_SCORE

DASHBOARD = Path(__file__).resolve().parents[1] / "src/machineguard/dashboard/app.py"


def historical_rows():
    scores = [52, 46, 40, 34, 28, 22, 16, 10, 4]
    timestamps = pd.date_range("2003-11-17", periods=len(scores), freq="3h")
    return [
        {
            "timestamp": timestamp.isoformat(),
            "anomaly_score": DEGRADED_REFERENCE_SCORE
            + (HEALTHY_REFERENCE_SCORE - DEGRADED_REFERENCE_SCORE) * score / 100,
            "anomaly_flag": True,
            "rms": 0.1 + i * 0.01,
            "std": 0.07,
            "peak": 0.52,
            "crest_factor": 3.9,
            "kurtosis": 4.1,
            "dominant_frequency": 987.30,
            "spectral_energy": 1_100_000,
        }
        for i, (timestamp, score) in enumerate(zip(timestamps, scores, strict=True))
    ]


def api_response(url, rows):
    response = Mock()
    payloads = {"measurements": rows, "alerts": [], "health": {"status": "ok"}, "bearings": []}
    response.json.return_value = payloads[url.rsplit("/", 1)[-1]]
    return response


def assert_chart_timestamps(app, expected):
    charts = app.get("vega_lite_chart")
    timeline_count = 0
    replay_cursors = []
    for chart in charts:
        timestamps = set()
        for dataset in chart.proto.datasets:
            table = pa.ipc.open_stream(dataset.data.data).read_all()
            if "timestamp" in table.column_names:
                values = pd.to_datetime(table["timestamp"].to_pylist())
                timestamps.update(values)
                if table.column_names == ["timestamp"]:
                    replay_cursors.extend(values)
        if timestamps:
            timeline_count += 1
            assert timestamps == expected
    assert timeline_count == 3
    assert replay_cursors == [max(expected)]


def test_initial_state_starts_on_first_observation_and_advances_one_at_a_time():
    initial = ReplayState()
    assert (initial.cursor, initial.speed, initial.running) == (0, 1, False)

    running = initial.start(total=4, now=10)
    assert running.running and running.cursor == 0
    assert running.advance(4, now=11.9) == running
    assert running.advance(4, now=12).cursor == 1
    assert running.advance(4, now=100).cursor == 1


def test_pause_and_reset_stop_advancement_and_resume_keeps_position():
    running = ReplayState().start(4, now=0).advance(4, now=2)
    paused = running.pause()
    assert paused.advance(4, now=100) == paused
    resumed = paused.start(4, now=100)
    assert resumed.cursor == 1
    assert resumed.advance(4, now=102).cursor == 2
    assert running.reset() == ReplayState()


@pytest.mark.parametrize(("speed", "interval"), [(1, 2.0), (5, 0.4), (20, 0.1)])
def test_speed_sets_the_tick_interval_for_running_playback(speed, interval):
    state = ReplayState().start(4, now=0).with_speed(speed, now=0)
    assert state.interval == interval
    assert state.advance(4, now=interval / 2).cursor == 0
    assert state.advance(4, now=interval).cursor == 1


def test_seek_pauses_and_final_cursor_stops_playback():
    state = ReplayState().start(4, now=0).seek(2, 4)
    assert (state.cursor, state.running) == (2, False)
    final = state.start(4, now=5).advance(4, now=7)
    assert (final.cursor, final.running) == (3, False)
    assert final.start(4, now=9) == final
    assert final.advance(4, now=10) == final


@pytest.mark.parametrize("count", [0, 1])
def test_empty_and_single_row_replay_stay_at_the_first_position(count):
    state = ReplayState().start(count, now=0).advance(count, now=10)
    assert state == ReplayState()
    assert len(visible_measurements(pd.DataFrame(index=range(count)), state)) == count


def test_visible_prefix_excludes_future_rows_and_leaves_snapshot_intact():
    measurements = pd.DataFrame(historical_rows())
    state = ReplayState().seek(2, len(measurements))
    visible = visible_measurements(measurements, state)

    pd.testing.assert_frame_equal(visible, measurements.iloc[:3])
    visible.loc[0, "anomaly_score"] = 1.0
    assert measurements.loc[0, "anomaly_score"] != 1.0


def test_snapshot_analytics_match_fresh_prefix_calculations():
    rows = historical_rows()
    with patch("httpx.get") as get:
        get.return_value.json.return_value = rows
        full = load_measurements()
        assert pd.notna(full["health_trend"].iloc[-1])
        assert full["rul_available"].any()
        for count in (1, 5, 7, len(rows)):
            get.return_value.json.return_value = rows[:count]
            from_prefix = load_measurements()
            visible = visible_measurements(full, ReplayState(cursor=count - 1))
            pd.testing.assert_frame_equal(visible, from_prefix, check_dtype=False)


def test_replay_controls_ignore_historical_date_filter_and_only_read_from_api():
    rows = historical_rows()
    timestamps = pd.date_range("2003-11-17 23:00", periods=len(rows), freq="10min")
    for row, timestamp in zip(rows, timestamps, strict=True):
        row["timestamp"] = timestamp.isoformat()
    with patch("httpx.get", side_effect=lambda url, **_: api_response(url, rows)) as get, patch(
        "httpx.post"
    ) as post:
        app = AppTest.from_file(DASHBOARD).run()
        app.sidebar.date_input[0].set_value((date(2003, 11, 18), date(2003, 11, 18))).run()
        get.reset_mock()
        app.sidebar.toggle[0].set_value(True).run()
        assert not app.exception
        assert not app.sidebar.date_input
        assert not any(button.label == "Predict bearing condition" for button in app.button)
        assert "Replay progress 1 / 9" in app.get("progress")[0].proto.text
        assert len(app.dataframe[-1].value) == 1
        assert any(caption.value == "No alerts have been confirmed." for caption in app.caption)
        assert_chart_timestamps(app, {pd.Timestamp(rows[0]["timestamp"])})

        next(button for button in app.button if button.label == "Start / Resume").click().run()
        assert app.session_state.replay_state.running
        app.session_state.replay_state = replace(app.session_state.replay_state, next_step_at=0)
        app.run()
        assert "Replay progress 2 / 9" in app.get("progress")[0].proto.text
        assert len(app.dataframe[-1].value) == 2
        assert_chart_timestamps(app, {pd.Timestamp(row["timestamp"]) for row in rows[:2]})
        next(button for button in app.button if button.label == "Pause").click().run()
        assert not app.session_state.replay_state.running
        assert not next(button for button in app.button if button.label == "Start / Resume").disabled

        app.number_input(key="replay_target").set_value(9)
        next(button for button in app.button if button.label == "Jump").click().run()
        assert "Replay progress 9 / 9" in app.get("progress")[0].proto.text
        assert any(caption.value == "Replay complete" for caption in app.caption)
        alerts = next(table.value for table in app.dataframe if "Severity" in table.value.columns)
        assert alerts["Severity"].tolist() == ["WARNING"]
        assert alerts["Started"].tolist() == ["2003-11-17 23:20:00"]
        next(button for button in app.button if button.label == "Reset").click().run()
        assert "Replay progress 1 / 9" in app.get("progress")[0].proto.text
        assert any(caption.value == "No alerts have been confirmed." for caption in app.caption)
        assert not app.exception
        assert get.call_count == 1
        assert get.call_args.args[0].endswith("/measurements")
        post.assert_not_called()

        app.sidebar.toggle[0].set_value(False).run()
        assert not app.exception
        assert app.sidebar.date_input
        assert "replay_state" not in app.session_state


@pytest.mark.parametrize("count", [0, 1])
def test_replay_dashboard_handles_empty_and_single_row_datasets(count):
    rows = historical_rows()[:count]
    with patch("httpx.get", side_effect=lambda url, **_: api_response(url, rows)):
        app = AppTest.from_file(DASHBOARD).run()
        app.sidebar.toggle[0].set_value(True).run()

    assert not app.exception
    if count == 0:
        assert any("available to replay" in item.value for item in app.info)
    else:
        assert "Replay progress 1 / 1" in app.get("progress")[0].proto.text
        assert next(button for button in app.button if button.label == "Start / Resume").disabled

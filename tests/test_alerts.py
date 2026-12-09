from unittest.mock import patch

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from psycopg.errors import UndefinedTable

from machineguard.api.main import app
from machineguard.services.alerts import Alert, detect_alert_episodes


def at(minute):
    return pd.Timestamp("2003-11-17") + pd.Timedelta(minutes=minute)


def readings(states, minutes=None):
    if minutes is None:
        minutes = range(0, 10 * len(states), 10)
    return pd.Series(states, index=pd.DatetimeIndex([at(minute) for minute in minutes]))


@pytest.mark.parametrize("states", [[], ["NORMAL"] * 4, ["DEGRADING"] * 2])
def test_no_alert_without_sustained_abnormal_health(states):
    assert detect_alert_episodes(readings(states)) == []


def test_sustained_degradation_confirms_one_warning():
    history = readings(["NORMAL"] + ["DEGRADING"] * 6)
    assert detect_alert_episodes(history) == [Alert("WARNING", at(30))]


def test_sustained_critical_opens_one_critical_alert_without_a_duplicate_warning():
    history = readings(["NORMAL"] + ["CRITICAL"] * 6)
    assert detect_alert_episodes(history) == [Alert("CRITICAL", at(30))]


def test_confirmed_critical_escalates_warning_and_never_downgrades_before_recovery():
    history = readings(["DEGRADING"] * 3 + ["CRITICAL"] * 4 + ["DEGRADING"] * 3)
    assert detect_alert_episodes(history) == [
        Alert("WARNING", at(20), at(50)),
        Alert("CRITICAL", at(50)),
    ]


def test_recovery_closes_alert_and_later_episode_can_open():
    history = readings(["DEGRADING"] * 3 + ["NORMAL"] * 3 + ["DEGRADING"] * 3)
    assert detect_alert_episodes(history) == [
        Alert("WARNING", at(20), at(50)),
        Alert("WARNING", at(80)),
    ]


def test_gap_breaks_streak_without_closing_an_existing_alert():
    history = readings(["DEGRADING"] * 6, [0, 10, 31, 51, 61, 90])
    assert detect_alert_episodes(history.iloc[:3]) == []
    assert detect_alert_episodes(history) == [Alert("WARNING", at(61))]


def test_missing_state_breaks_streak_and_recovery():
    history = readings(["DEGRADING", "DEGRADING", None, "DEGRADING", "DEGRADING",
                        "DEGRADING", "NORMAL", "NORMAL", None, "NORMAL"])
    assert detect_alert_episodes(history) == [Alert("WARNING", at(50))]


def test_replay_prefix_excludes_future_alerts_and_future_closures():
    history = readings(["DEGRADING"] * 3 + ["CRITICAL"] * 3 + ["NORMAL"] * 3)
    assert detect_alert_episodes(history.iloc[:2]) == []
    assert detect_alert_episodes(history.iloc[:5]) == [Alert("WARNING", at(20))]
    assert detect_alert_episodes(history.iloc[:8]) == [
        Alert("WARNING", at(20), at(50)), Alert("CRITICAL", at(50)),
    ]
    expected = [Alert("WARNING", at(20), at(50)), Alert("CRITICAL", at(50), at(80))]
    assert detect_alert_episodes(history) == expected
    assert detect_alert_episodes(history) == expected


def test_alert_endpoint_reads_persisted_alerts_for_the_requested_bearing():
    alerts = [{"bearing_name": "Bearing 4", "severity": "WARNING",
               "started_at": "2003-11-17T00:20:00", "ended_at": None}]
    with patch("machineguard.api.main.list_recent_alerts", return_value=alerts) as read:
        response = TestClient(app).get("/alerts?bearing_id=7")
    assert response.status_code == 200
    assert response.json() == alerts
    read.assert_called_once_with(7)


def test_alert_endpoint_reports_pending_migration():
    with patch("machineguard.api.main.list_recent_alerts", side_effect=UndefinedTable):
        response = TestClient(app).get("/alerts")
    assert response.status_code == 503

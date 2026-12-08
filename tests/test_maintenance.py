import pytest

from machineguard.services.maintenance import recommend_maintenance


@pytest.mark.parametrize(
    ("state", "trend", "action", "severity"),
    [
        ("NORMAL", "STABLE", "CONTINUE MONITORING", "low"),
        ("NORMAL", "DEGRADING", "CONTINUE MONITORING", "low"),
        ("NORMAL", "RAPIDLY_DEGRADING", "CONTINUE MONITORING", "low"),
        ("NORMAL", None, "CONTINUE MONITORING", "low"),
        ("DEGRADING", "STABLE", "SCHEDULE INSPECTION", "medium"),
        ("DEGRADING", "DEGRADING", "SCHEDULE INSPECTION", "medium"),
        ("DEGRADING", "RAPIDLY_DEGRADING", "INSPECT WITHIN 24 HOURS", "high"),
        ("DEGRADING", None, "SCHEDULE INSPECTION", "medium"),
        ("CRITICAL", "STABLE", "INSPECT WITHIN 24 HOURS", "high"),
        ("CRITICAL", "DEGRADING", "INSPECT WITHIN 24 HOURS", "high"),
        ("CRITICAL", "RAPIDLY_DEGRADING", "REPLACEMENT RECOMMENDED", "critical"),
        ("CRITICAL", None, "INSPECT WITHIN 24 HOURS", "high"),
    ],
)
def test_recommendation_uses_health_state_and_trend(state, trend, action, severity):
    recommendation = recommend_maintenance(state, trend)

    assert recommendation["action"] == action
    assert recommendation["severity"] == severity
    assert f"Smoothed health is {state}." in recommendation["reason"]
    if trend is None:
        assert "trend is unavailable" in recommendation["reason"]


@pytest.mark.parametrize("state", ["NORMAL", "DEGRADING", "CRITICAL"])
def test_low_experimental_rul_adds_context_without_escalating(state):
    baseline = recommend_maintenance(state, "STABLE")
    recommendation = recommend_maintenance(state, "STABLE", rul_hours=1.0)

    assert recommendation["action"] == baseline["action"]
    assert recommendation["severity"] == baseline["severity"]
    assert "Experimental RUL is 1.0 h" in recommendation["reason"]


@pytest.mark.parametrize("rul_hours", [None, float("nan"), float("inf"), -1.0])
def test_unavailable_rul_does_not_block_replacement_when_both_signals_qualify(rul_hours):
    recommendation = recommend_maintenance("CRITICAL", "RAPIDLY_DEGRADING", rul_hours)

    assert recommendation["action"] == "REPLACEMENT RECOMMENDED"
    assert "Experimental RUL" not in recommendation["reason"]


def test_feature_deviations_are_supporting_context_and_output_is_deterministic():
    drivers = [
        {"feature": "dominant_frequency", "deviation": None},
        {"feature": "rms", "deviation": 40.46},
        {"feature": "spectral_energy", "deviation": -5.25},
        {"feature": "peak", "deviation": 4.0},
    ]
    recommendation = recommend_maintenance("CRITICAL", "STABLE", None, drivers)

    assert recommendation["action"] == recommend_maintenance("CRITICAL", "STABLE")["action"]
    assert "RMS (+40.46) and spectral energy (-5.25)" in recommendation["reason"]
    assert "dominant frequency" not in recommendation["reason"]
    assert "peak" not in recommendation["reason"]
    assert recommendation == recommend_maintenance("CRITICAL", "STABLE", None, drivers)


@pytest.mark.parametrize(
    ("state", "trend", "error"),
    [
        ("UNKNOWN", "STABLE", "Unknown health state"),
        (None, "STABLE", "Unknown health state"),
        ("NORMAL", "IMPROVING", "Unknown degradation trend"),
    ],
)
def test_invalid_inputs_are_rejected(state, trend, error):
    with pytest.raises(ValueError, match=error):
        recommend_maintenance(state, trend)

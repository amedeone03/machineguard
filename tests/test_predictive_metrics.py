import pandas as pd
import pytest

from machineguard.evaluation.predictive_metrics import (
    WARNING_STATES,
    compute_detected_fraction,
    compute_lead_time,
    evaluate_degradation,
    find_episode_confirmations,
)


CUTOFF = pd.Timestamp("2003-11-15")


def at(minute):
    return CUTOFF + pd.Timedelta(minutes=minute)


def history(minutes, raw, smoothed=None):
    return pd.DataFrame(
        {"health_state": raw, "smoothed_health_state": raw if smoothed is None else smoothed},
        index=pd.DatetimeIndex([at(minute) for minute in minutes]),
    )


@pytest.mark.parametrize("states", [["NORMAL"] * 3, ["NORMAL", "CRITICAL", "NORMAL"]])
def test_no_sustained_warning_from_normal_or_isolated_states(states):
    result = evaluate_degradation(history([0, 10, 20], states), healthy_cutoff=CUTOFF)

    assert result["first_sustained_warning_timestamp"] is None
    assert result["first_sustained_critical_timestamp"] is None
    assert result["warning_lead_time_hours"] is None
    assert result["smoothing_detection_delay_minutes"] is None
    assert result["total_warning_episodes"] == 0


def test_warning_and_critical_confirm_independently_at_the_third_reading():
    data = history([0, 10, 20, 30, 40], ["DEGRADING", "DEGRADING"] + ["CRITICAL"] * 3)
    result = evaluate_degradation(data, healthy_cutoff=CUTOFF)

    assert result["first_sustained_warning_timestamp"] == at(20)
    assert result["first_sustained_critical_timestamp"] == at(40)
    assert result["total_warning_episodes"] == 1
    assert result["critical_lead_time_hours"] == 0.0


def test_warning_confirmation_does_not_change_when_future_rows_are_added():
    data = history([0, 10, 20, 30], ["DEGRADING", "DEGRADING", "CRITICAL", "NORMAL"])
    states = data["smoothed_health_state"]

    assert find_episode_confirmations(states.iloc[:2], WARNING_STATES) == []
    assert find_episode_confirmations(states.iloc[:3], WARNING_STATES) == [at(20)]
    assert find_episode_confirmations(states, WARNING_STATES) == [at(20)]


def test_normal_reading_ends_an_episode_and_allows_another_confirmation():
    data = history(range(0, 80, 10), ["DEGRADING"] * 3 + ["NORMAL"] + ["CRITICAL"] * 4)

    assert find_episode_confirmations(data["smoothed_health_state"], WARNING_STATES) == [
        at(20), at(60)
    ]


def test_warning_crossing_cutoff_is_counted_at_confirmation():
    data = history([-20, -10, 0, 10], ["DEGRADING"] * 4)
    result = evaluate_degradation(data, healthy_cutoff=CUTOFF)

    assert result["first_sustained_warning_timestamp"] == CUTOFF
    assert result["false_warning_episodes"] == 0
    assert result["total_warning_episodes"] == 1


def test_healthy_period_warning_that_continues_after_cutoff_is_counted_only_once():
    data = history([-30, -20, -10, 0, 10], ["DEGRADING"] * 5)
    result = evaluate_degradation(data, healthy_cutoff=CUTOFF)

    assert result["first_sustained_warning_timestamp"] is None
    assert result["false_warning_episodes"] == 1
    assert result["total_warning_episodes"] == 1


@pytest.mark.parametrize("second_gap", [6, 20])
def test_irregular_gaps_up_to_the_limit_preserve_persistence(second_gap):
    data = history([0, 4, 4 + second_gap], ["DEGRADING"] * 3)

    assert find_episode_confirmations(data["smoothed_health_state"], WARNING_STATES) == [
        at(4 + second_gap)
    ]


def test_large_gap_ends_a_confirmed_warning_even_when_state_does_not_change():
    data = history([0, 10, 20, 41, 46, 51], ["CRITICAL"] * 6)

    assert find_episode_confirmations(data["smoothed_health_state"], WARNING_STATES) == [
        at(20), at(51)
    ]


def test_missing_state_breaks_persistence_and_is_excluded_from_detection_fraction():
    data = history([0, 5, 10, 15, 20, 25], [
        "DEGRADING", "CRITICAL", None, "DEGRADING", "CRITICAL", "NORMAL"
    ])
    result = evaluate_degradation(data, healthy_cutoff=CUTOFF)

    assert result["total_warning_episodes"] == 0
    assert result["degraded_period_detected_fraction"] == pytest.approx(4 / 5)


def test_raw_and_smoothed_detections_use_the_same_persistence_rule():
    data = history(
        [0, 10, 20, 30, 40, 50],
        ["DEGRADING"] * 3 + ["NORMAL"] * 3,
        ["NORMAL"] * 2 + ["DEGRADING"] * 3 + ["NORMAL"],
    )
    result = evaluate_degradation(data, healthy_cutoff=CUTOFF)

    assert result["raw_first_warning_observation_timestamp"] == at(0)
    assert result["raw_first_warning_timestamp"] == at(20)
    assert result["smoothed_first_warning_timestamp"] == at(40)
    assert result["smoothing_detection_delay_minutes"] == 20.0


def test_lead_time_ends_at_final_recorded_measurement_even_if_unscored():
    data = history([0, 10, 20, 110], ["CRITICAL"] * 3 + [None])
    result = evaluate_degradation(data, healthy_cutoff=CUTOFF)

    assert result["final_recorded_measurement_timestamp"] == at(110)
    assert result["warning_lead_time_hours"] == 1.5
    assert result["critical_lead_time_hours"] == 1.5
    assert compute_lead_time(None, at(110)) is None


def test_detection_fraction_uses_scored_rows_at_or_after_cutoff():
    data = history([-5, 0, 5, 35], ["CRITICAL", "NORMAL", "DEGRADING", None])

    assert compute_detected_fraction(data["smoothed_health_state"], CUTOFF) == 0.5
    assert compute_detected_fraction(data["smoothed_health_state"], at(20)) is None

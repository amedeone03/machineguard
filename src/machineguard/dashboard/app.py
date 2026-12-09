from dataclasses import asdict
from time import monotonic

import altair as alt
import httpx
import pandas as pd
import streamlit as st

from machineguard.dashboard.api_client import (
    API_BASE_URL,
    check_api_health,
    predict_anomaly,
)
from machineguard.dashboard.data import load_fleet, load_measurements
from machineguard.dashboard.presentation import (
    DASHBOARD_STYLES,
    HEALTH_TONES,
    TREND_TONES,
    action_html,
    card_html,
    driver_bars,
    header_html,
    health_trajectory,
)
from machineguard.dashboard.replay import (
    PLAYBACK_INTERVALS,
    ReplayState,
    visible_measurements,
)
from machineguard.models.explain import (
    compute_feature_deviations,
    load_healthy_feature_baseline,
    rank_degradation_drivers,
)
from machineguard.models.health import (
    CRITICAL_MAX_HEALTH_SCORE,
    NORMAL_MIN_HEALTH_SCORE,
)
from machineguard.services.alerts import detect_alert_episodes
from machineguard.services.fleet import PRIMARY_BEARING, bearing_alert_states
from machineguard.services.maintenance import recommend_maintenance

ANOMALY_THRESHOLD = -0.06108184766069839
FEATURE_LABELS = {
    "rms": "RMS",
    "std": "Standard deviation",
    "peak": "Peak",
    "crest_factor": "Crest factor",
    "kurtosis": "Kurtosis",
    "dominant_frequency": "Dominant frequency",
    "spectral_energy": "Spectral energy",
}


st.set_page_config(
    page_title="MachineGuard",
    page_icon="⚙️",
    layout="wide",
)


replay_enabled = st.sidebar.toggle("Live Replay")
if not replay_enabled:
    try:
        fleet = load_fleet()
    except httpx.HTTPError:
        fleet = []
    st.session_state.fleet_assets = {
        row["id"]: {"name": row["name"], "axis": row["axis"]} for row in fleet
    }

assets = st.session_state.get("fleet_assets") or {
    PRIMARY_BEARING.id: {"name": PRIMARY_BEARING.name, "axis": PRIMARY_BEARING.axis}
}
if st.session_state.get("selected_bearing_id") not in assets:
    st.session_state.selected_bearing_id = min(assets)
bearing_id = st.sidebar.selectbox(
    "Selected bearing", sorted(assets), key="selected_bearing_id",
    format_func=lambda value: assets[value]["name"],
)
bearing = assets[bearing_id]
is_primary = bearing_id == PRIMARY_BEARING.id
context = f"NASA IMS · {bearing['name'].upper()}"
if bearing["axis"]:
    context += f" · {bearing['axis']}-AXIS"
st.html(DASHBOARD_STYLES)
st.html(header_html(replay_enabled, context))


def anomaly_status(flag):
    if pd.isna(flag):
        return "Unscored"
    return "Flagged" if flag else "Within baseline"


if not replay_enabled and fleet:
    st.subheader("Fleet overview")
    st.dataframe([
        {
            "Bearing": row["name"],
            "Active alert": row["active_alert_severity"] or "—",
            "Health / 100": row["health_score"],
            "Health state": row["health_state"] or "N/A",
            "Anomaly": anomaly_status(row["anomaly_flag"]),
            "Recommended action": row["recommendation"] or "N/A",
            "Trend": row["trend"] or "N/A",
            "Latest measurement": row["latest_timestamp"],
            "Anomaly score": row["anomaly_score"],
        } for row in fleet
    ], hide_index=True, width="stretch", height="auto", column_config={
        "Health / 100": st.column_config.NumberColumn(format="%.1f"),
        "Anomaly score": st.column_config.NumberColumn(format="%.4f"),
    })


def render_prediction():
    try:
        health = check_api_health()

        st.success(
            f"API status: {health['status']}"
        )

    except Exception as exc:
        st.error(
            f"API unavailable: {exc}"
        )


    with st.form("prediction_form"):
        col1, col2 = st.columns(2)

        with col1:
            rms = st.number_input(
                "RMS",
                value=0.063,
                format="%.6f",
            )

            std = st.number_input(
                "Standard deviation",
                value=0.063,
                format="%.6f",
            )

            peak = st.number_input(
                "Peak",
                value=0.36,
                format="%.6f",
            )

            crest_factor = st.number_input(
                "Crest factor",
                value=5.7,
                format="%.6f",
            )

        with col2:
            kurtosis = st.number_input(
                "Kurtosis",
                value=3.4,
                format="%.6f",
            )

            dominant_frequency = st.number_input(
                "Dominant frequency",
                value=45.0,
                format="%.2f",
            )

            spectral_energy = st.number_input(
                "Spectral energy",
                value=100.0,
                format="%.2f",
            )

        submitted = st.form_submit_button(
            "Predict bearing condition"
        )


    if submitted:
        features = {
            "rms": rms,
            "std": std,
            "peak": peak,
            "crest_factor": crest_factor,
            "kurtosis": kurtosis,
            "dominant_frequency": dominant_frequency,
            "spectral_energy": spectral_energy,
        }

        try:
            prediction = predict_anomaly(features)

            result_col1, result_col2, result_col3 = st.columns(3)

            result_col1.metric(
                "Status",
                prediction["status"],
            )

            result_col2.metric(
                "Anomaly score",
                f"{prediction['anomaly_score']:.4f}",
            )

            result_col3.metric(
                "Anomaly flag",
                str(prediction["anomaly_flag"]),
            )

        except Exception as exc:
            st.error(
                f"Prediction failed: {exc}"
            )


def render_overview(measurements, filtered_measurements, replay_time=None):
    # ---------------------------------------------------------
    # Current bearing health
    # Based on the latest visible measurement
    # ---------------------------------------------------------

    latest_measurement = measurements.iloc[-1]

    if not is_primary:
        st.subheader("Current machine condition")
        score = latest_measurement["anomaly_score"]
        flag = latest_measurement["anomaly_flag"]
        score_card, status_card, rms_card = st.columns(3)
        with score_card:
            st.html(card_html("Latest anomaly score", f"{score:.4f}" if pd.notna(score) else "N/A"))
        with status_card:
            tone = "degrading" if pd.notna(flag) and flag else "neutral"
            st.html(card_html("Anomaly status", anomaly_status(flag), tone=tone, trend=True))
        with rms_card:
            rms = latest_measurement["rms"]
            st.html(card_html("Latest RMS", f"{rms:.4f}" if pd.notna(rms) else "N/A"))
        st.info("Calibrated health, trend, RUL, feature explanations, and maintenance recommendations are available for Bearing 4.")
        return

    latest_smoothed_score = latest_measurement["smoothed_health_score"]
    latest_smoothed_state = latest_measurement["smoothed_health_state"]
    latest_trend = latest_measurement["health_trend"]
    latest_health_change = latest_measurement["health_change_per_24h"]
    latest_rul = latest_measurement["rul_hours"]
    latest_score = latest_measurement["anomaly_score"]
    latest_rms = latest_measurement["rms"]


    st.subheader("Current machine condition")
    score = f"{latest_smoothed_score:.1f} / 100" if pd.notna(latest_smoothed_score) else "N/A"
    state = latest_smoothed_state if pd.notna(latest_smoothed_state) else "N/A"
    trend = latest_trend.replace("_", " ") if pd.notna(latest_trend) else "N/A"
    rate = (
        f"{latest_health_change:+.1f} points / 24 h"
        if pd.notna(latest_health_change) else "24-hour change unavailable"
    )
    rul = f"{latest_rul:.1f} h" if latest_measurement["rul_available"] else "N/A"

    health_col, trend_col, rul_col = st.columns([1.2, 1, 1])
    with health_col:
        st.html(card_html(
            "Smoothed health", score, badge=state, tone=HEALTH_TONES.get(state, "neutral")
        ))
    with trend_col:
        st.html(card_html(
            "Degradation trend", trend, detail=rate,
            tone=TREND_TONES.get(latest_trend, "neutral"), trend=True,
        ))
    with rul_col:
        st.html(card_html("Experimental RUL", rul, detail="Time to the critical health boundary"))

    raw_health = latest_measurement["health_score"]
    raw_anomaly = f"{latest_score:.4f}" if pd.notna(latest_score) else "N/A"
    rms = f"{latest_rms:.4f}" if pd.notna(latest_rms) else "N/A"
    raw_score = f"{raw_health:.1f} / 100" if pd.notna(raw_health) else "N/A"
    st.caption(f"Latest RMS {rms} · Raw anomaly score {raw_anomaly} · Raw health {raw_score}")

    deviations = compute_feature_deviations(latest_measurement, load_healthy_feature_baseline())
    top_deviations = rank_degradation_drivers(deviations)[:3]

    st.subheader(
        "Recommended action",
        help="Rule-based decision support using MachineGuard's health indicators.",
    )
    if pd.notna(latest_smoothed_state):
        recommendation = recommend_maintenance(
            latest_smoothed_state,
            latest_trend if pd.notna(latest_trend) else None,
            rul_hours=latest_rul if latest_measurement["rul_available"] else None,
            top_degradation_drivers=top_deviations,
        )
        st.html(action_html(recommendation))
    else:
        st.info("A scored health state is required for a maintenance recommendation.")

    st.subheader("Health trajectory")
    if filtered_measurements["smoothed_health_score"].notna().any():
        st.altair_chart(health_trajectory(filtered_measurements, replay_time), width="stretch")
        thresholds = (
            f"Normal ≥ {NORMAL_MIN_HEALTH_SCORE:.2f} · "
            f"Critical ≤ {CRITICAL_MAX_HEALTH_SCORE:.2f} · Degrading between the thresholds"
        )
        cursor_note = " · Dashed vertical line marks the replay cursor" if replay_time is not None else ""
        st.caption(thresholds + cursor_note)
    else:
        st.info("No smoothed health scores are available in the selected period.")

    st.subheader("Degradation drivers")
    st.caption("Signed deviation from the healthy baseline")

    if top_deviations:
        deviation_table = pd.DataFrame(top_deviations)[
            ["feature", "value", "healthy_reference", "deviation"]
        ]
        deviation_table["feature"] = deviation_table["feature"].map(FEATURE_LABELS)
        drivers_col, references_col = st.columns([1.35, 1], gap="medium")
        with drivers_col:
            st.altair_chart(driver_bars(deviation_table), width="stretch")
        with references_col:
            st.dataframe(
                deviation_table,
                hide_index=True,
                width="stretch",
                height=143,
                column_config={
                    "feature": "Feature",
                    "value": st.column_config.NumberColumn("Latest value", format="%.5g"),
                    "healthy_reference": st.column_config.NumberColumn("Healthy median", format="%.5g"),
                    "deviation": st.column_config.NumberColumn("Scaled deviation", format="%+.2f"),
                },
            )
    else:
        st.info("No standardized feature deviations are available for the latest measurement.")

    for row in deviations:
        if row["difference"] is not None and row["deviation"] is None:
            st.caption(
                f"{FEATURE_LABELS[row['feature']]} is {row['value']:,.6g} with a healthy "
                f"median of {row['healthy_reference']:,.6g}. The healthy spread is too "
                "narrow for a standardized deviation."
            )


def render_diagnostics(filtered_measurements):
    # ---------------------------------------------------------
    # Selected period summary
    # ---------------------------------------------------------

    st.subheader("Selected period summary")

    total_measurements = len(filtered_measurements)

    anomalous_measurements = int(
        filtered_measurements["anomaly_flag"]
        .fillna(False)
        .sum()
    )

    anomaly_percentage = (
        anomalous_measurements / total_measurements * 100
        if total_measurements > 0
        else 0
    )

    if not filtered_measurements.empty:
        minimum_anomaly_score = (
            filtered_measurements["anomaly_score"].min()
        )
    else:
        minimum_anomaly_score = None


    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        label="Measurements",
        value=total_measurements,
    )

    col2.metric(
        label="Anomalous measurements",
        value=anomalous_measurements,
    )

    col3.metric(
        label="Anomaly rate",
        value=f"{anomaly_percentage:.1f}%",
    )

    col4.metric(
        label="Minimum anomaly score",
        value=(
            f"{minimum_anomaly_score:.4f}"
            if minimum_anomaly_score is not None
            else "N/A"
        ),
    )


    # ---------------------------------------------------------
    # RMS chart
    # ---------------------------------------------------------

    st.subheader("RMS vibration over time")

    if filtered_measurements.empty:
        st.info(
            "No measurements are available for the selected date range."
        )

    else:
        st.line_chart(
            filtered_measurements,
            x="timestamp",
            y="rms",
        )


    # ---------------------------------------------------------
    # Anomaly score chart
    # ---------------------------------------------------------

    st.subheader("Anomaly score over time")

    anomaly_data = filtered_measurements.dropna(
        subset=["anomaly_score"]
    ).copy()


    if anomaly_data.empty:
        st.info(
            "No anomaly scores are available for the selected date range."
        )

    else:
        score_line = (
            alt.Chart(anomaly_data)
            .mark_line()
            .encode(
                x=alt.X(
                    "timestamp:T",
                    title="Timestamp",
                ),
                y=alt.Y(
                    "anomaly_score:Q",
                    title="Anomaly score",
                ),
                tooltip=[
                    alt.Tooltip(
                        "timestamp:T",
                        title="Timestamp",
                    ),
                    alt.Tooltip(
                        "anomaly_score:Q",
                        title="Anomaly score",
                        format=".4f",
                    ),
                ],
            )
        )

        anomalous_points = (
            alt.Chart(
                anomaly_data[
                    anomaly_data["anomaly_flag"].eq(True)
                ]
            )
            .mark_circle(
                size=35
            )
            .encode(
                x=alt.X(
                    "timestamp:T",
                    title="Timestamp",
                ),
                y=alt.Y(
                    "anomaly_score:Q",
                    title="Anomaly score",
                ),
                tooltip=[
                    alt.Tooltip(
                        "timestamp:T",
                        title="Timestamp",
                    ),
                    alt.Tooltip(
                        "anomaly_score:Q",
                        title="Anomaly score",
                        format=".4f",
                    ),
                ],
            )
        )

        threshold_line = (
            alt.Chart(
                {
                    "values": [
                        {
                            "threshold": ANOMALY_THRESHOLD
                        }
                    ]
                }
            )
            .mark_rule(
                strokeDash=[6, 4]
            )
            .encode(
                y=alt.Y(
                    "threshold:Q",
                    title="Anomaly score",
                )
            )
        )

        anomaly_chart = score_line + anomalous_points
        if is_primary:
            anomaly_chart = anomaly_chart + threshold_line

        st.altair_chart(anomaly_chart.properties(height=400), width="stretch")

        if is_primary:
            st.caption(
                f"Anomaly threshold: {ANOMALY_THRESHOLD:.4f}. "
                "Scores below the threshold are classified as anomalous."
            )




def render_recent_alerts(alerts):
    st.subheader("Recent alerts")
    if not alerts:
        st.caption("No alerts have been confirmed.")
        return

    records = []
    for alert in alerts:
        severity = alert["severity"]
        condition = "a sustained critical condition" if severity == "CRITICAL" else "sustained degradation"
        end = alert["ended_at"]
        records.append({
            "Severity": severity,
            "Started": pd.Timestamp(alert["started_at"]).strftime("%Y-%m-%d %H:%M:%S"),
            "Status": "CLOSED" if end is not None else "OPEN",
            "Ended": pd.Timestamp(end).strftime("%Y-%m-%d %H:%M:%S") if end is not None else "—",
            "Message": f"{alert['bearing_name']} entered {condition}.",
        })
    st.dataframe(records, hide_index=True, width="stretch", height="auto")


def render_recent_measurements(filtered_measurements):
    # ---------------------------------------------------------
    # Recent measurements
    # ---------------------------------------------------------

    st.subheader("Recent measurements")

    recent_measurements = filtered_measurements.tail(20)
    health_columns = [
        "timestamp",
        "smoothed_health_score",
        "smoothed_health_state",
        "health_trend",
        "health_change_per_24h",
        "health_score",
        "health_state",
    ]

    st.dataframe(
        recent_measurements,
        width="stretch",
        height=300,
        column_order=health_columns + recent_measurements.columns.difference(
            health_columns, sort=False
        ).tolist(),
        column_config={
            "health_score": st.column_config.NumberColumn(
                "Raw health score", format="%.2f"
            ),
            "health_state": "Raw health state",
            "smoothed_health_score": st.column_config.NumberColumn(
                "Smoothed health score", format="%.2f"
            ),
            "smoothed_health_state": "Smoothed health state",
            "health_trend": "Degradation trend",
            "health_change_per_24h": st.column_config.NumberColumn(
                "Health change per 24 h", format="%+.2f"
            ),
            "health_change_per_hour": None,
            "rul_hours": None,
            "predicted_end_timestamp": None,
            "rul_available": None,
        },
    )


def render_replay(measurements, replay_bearing_id, bearing_name):
    st.sidebar.caption("Replay shows all observations through the current position.")
    overview = st.empty()
    with st.container(border=True):
        st.subheader("Live Replay", anchor="live-replay")
        st.caption("Simulated live stream from historical NASA IMS measurements.")

        state = st.session_state.replay_state
        speed = st.selectbox(
            "Playback speed",
            list(PLAYBACK_INTERVALS),
            key="replay_speed",
            width=220,
            format_func=lambda value: f"{value}x",
        )
        state = state.with_speed(speed, monotonic())
        total = len(measurements)
        start, pause, reset = st.columns(3)
        if start.button(
            "Start / Resume", disabled=state.running or state.cursor + 1 >= total,
            type="primary", width="stretch",
        ):
            st.session_state.replay_state = state.start(total, monotonic())
            st.rerun()
        if pause.button("Pause", disabled=not state.running, width="stretch"):
            st.session_state.replay_state = state.pause()
            st.rerun()
        if reset.button("Reset", width="stretch"):
            st.session_state.replay_state = state.reset()
            st.session_state.replay_target = 1
            st.rerun()

        with st.form("replay_jump"):
            target = st.number_input(
                "Jump to observation", min_value=1, max_value=total, key="replay_target"
            )
            if st.form_submit_button("Jump"):
                st.session_state.replay_state = state.seek(target - 1, total)
                st.rerun()
        st.session_state.replay_state = state
        replay_status = st.empty()
    detail = st.empty()

    @st.fragment(run_every=state.interval if state.running else None)
    def playback():
        if st.session_state.get("replay_bearing_id") != replay_bearing_id:
            return
        previous = st.session_state.replay_state
        current = previous.advance(total, monotonic())
        st.session_state.replay_state = current
        if previous.running and not current.running:
            st.rerun()

        visible = visible_measurements(measurements, current)
        position = len(visible)
        timestamp = visible["timestamp"].iloc[-1]
        with replay_status.container():
            st.progress(position / total, text=f"Replay progress {position:,} / {total:,}")
            st.caption(f"Current replay time {timestamp:%Y-%m-%d %H:%M:%S}")
            if position == total:
                st.caption("Replay complete")
        with overview.container():
            render_overview(visible, visible, replay_time=timestamp)
        with detail.container():
            indexed = visible.set_index("timestamp")
            states = bearing_alert_states(
                replay_bearing_id, indexed["anomaly_score"], indexed["anomaly_flag"]
            )
            alerts = detect_alert_episodes(states)
            render_recent_alerts([
                {"bearing_name": bearing_name, **asdict(alert)} for alert in reversed(alerts[-10:])
            ])
            with st.expander("Signal diagnostics"):
                render_diagnostics(visible)
            render_recent_measurements(visible)

    playback()


replay_keys = ("replay_measurements", "replay_state", "replay_target", "replay_speed", "replay_bearing_id")
if not replay_enabled or st.session_state.get("replay_bearing_id") != bearing_id:
    for key in replay_keys:
        st.session_state.pop(key, None)

if replay_enabled:
    if "replay_measurements" not in st.session_state:
        st.session_state.replay_measurements = load_measurements(bearing_id)
        st.session_state.replay_state = ReplayState()
        st.session_state.replay_bearing_id = bearing_id
    measurements = st.session_state.replay_measurements
    if measurements.empty:
        st.info("No historical measurements are available to replay.")
    else:
        render_replay(measurements, bearing_id, bearing["name"])
else:
    measurements = load_measurements(bearing_id)
    if measurements.empty:
        st.info("No historical measurements are available.")
        if is_primary:
            with st.expander("Live prediction"):
                render_prediction()
        st.stop()

    st.sidebar.header("Filters")

    min_date = measurements["timestamp"].min().date()
    max_date = measurements["timestamp"].max().date()

    selected_dates = st.sidebar.date_input(
        "Date range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
        key=f"bearing_dates_{bearing_id}",
    )


    if len(selected_dates) == 2:
        start_date, end_date = selected_dates

        filtered_measurements = measurements[
            measurements["timestamp"]
            .dt.date
            .between(
                start_date,
                end_date,
            )
        ]
    else:
        filtered_measurements = measurements

    render_overview(measurements, filtered_measurements)
    try:
        params = {} if is_primary else {"bearing_id": bearing_id}
        response = httpx.get(f"{API_BASE_URL}/alerts", params=params, timeout=10.0)
        response.raise_for_status()
        render_recent_alerts(response.json())
    except httpx.HTTPError:
        st.subheader("Recent alerts")
        st.info("Saved alerts are unavailable. Check the local API and alert migration.")
    with st.expander("Signal diagnostics"):
        render_diagnostics(filtered_measurements)
    if is_primary:
        with st.expander("Live prediction"):
            render_prediction()
    render_recent_measurements(filtered_measurements)

from html import escape

import altair as alt
import pandas as pd

from machineguard.models.health import (
    CRITICAL_MAX_HEALTH_SCORE,
    NORMAL_MIN_HEALTH_SCORE,
)

DASHBOARD_STYLES = """
<style>
    .stMainBlockContainer { max-width: 90rem; padding-top: 3.25rem; }
    .mg-header {
        display: flex; align-items: flex-end; justify-content: space-between;
        flex-wrap: wrap; gap: 1rem; padding: .8rem 0 .85rem;
        border-top: 4px solid #086c73; border-bottom: 1px solid #cdd9e1;
    }
    .mg-header h1 { margin: 0; padding: 0; font-size: clamp(2.1rem, 3.5vw, 3.2rem); }
    .mg-header p { margin: .25rem 0 0; color: #435b6b; font-size: 1.05rem; }
    .mg-header-meta { display: flex; align-items: flex-end; flex-direction: column; gap: .55rem; }
    .mg-context { color: #435b6b; font-size: .78rem; font-weight: 650; letter-spacing: .06em; }
    .mg-card, .mg-action {
        background: #fff; border: 1px solid #cdd9e1; border-radius: .6rem;
        padding: .95rem 1.1rem;
    }
    .mg-card { min-height: 8.25rem; border-top: 3px solid var(--mg-accent); }
    .mg-action { border-left: 4px solid var(--mg-accent); }
    .mg-normal { --mg-accent: #218059; --mg-ink: #12563a; --mg-tint: #e6f4ec; }
    .mg-degrading { --mg-accent: #956100; --mg-ink: #744700; --mg-tint: #fff1d7; }
    .mg-critical { --mg-accent: #a9313d; --mg-ink: #962634; --mg-tint: #fbe9eb; }
    .mg-neutral { --mg-accent: #647888; --mg-ink: #435b6b; --mg-tint: #e8eef2; }
    .mg-replay { --mg-ink: #07545b; --mg-tint: #dceff0; }
    .mg-badge {
        display: inline-block; padding: .2rem .55rem; border-radius: .25rem;
        background: var(--mg-tint); color: var(--mg-ink) !important;
        font-size: .74rem; font-weight: 700; letter-spacing: .05em;
    }
    .mg-card-label { color: #435b6b; font-size: .85rem; font-weight: 650; }
    .mg-card-value {
        margin: .4rem 0 .45rem; color: #142b3b; font-size: clamp(1.58rem, 2.4vw, 2.5rem);
        font-weight: 700; line-height: 1.08; font-variant-numeric: tabular-nums;
    }
    .mg-card-value.mg-trend { font-size: clamp(1.12rem, 1.8vw, 1.75rem); line-height: 1.3; }
    .mg-card p, .mg-action p { margin: .45rem 0 0; color: #435b6b; font-size: .86rem; }
    .mg-action-heading { display: flex; flex-wrap: wrap; align-items: center; gap: .65rem; }
    .mg-action-heading strong { color: #142b3b; font-size: 1.15rem; }
    @media (max-width: 640px) {
        .mg-header-meta { align-items: flex-start; }
        .mg-card { min-height: 0; }
    }
</style>
"""

HEALTH_TONES = {"NORMAL": "normal", "DEGRADING": "degrading", "CRITICAL": "critical"}
TREND_TONES = {"STABLE": "normal", "DEGRADING": "degrading", "RAPIDLY_DEGRADING": "critical"}
ACTION_TONES = {"low": "normal", "medium": "degrading", "high": "degrading", "critical": "critical"}


def header_html(replay_enabled, context="NASA IMS · BEARING 4 · X-AXIS"):
    mode = (
        '<a href="#live-replay" class="mg-badge mg-replay">REPLAY MODE</a>'
        if replay_enabled else '<span class="mg-badge mg-neutral">HISTORICAL MODE</span>'
    )
    return f"""
    <header class="mg-header">
        <div><h1>MachineGuard</h1><p>Predictive Maintenance Control Center</p></div>
        <div class="mg-header-meta">
            <span class="mg-context">{escape(context)}</span>
            {mode}
        </div>
    </header>
    """


def card_html(label, value, *, tone="neutral", badge=None, detail=None, trend=False):
    badge_html = f'<span class="mg-badge">{escape(badge)}</span>' if badge else ""
    detail_html = f"<p>{escape(detail)}</p>" if detail else ""
    trend_class = " mg-trend" if trend else ""
    return f"""
    <div class="mg-card mg-{tone}">
        <div class="mg-card-label">{escape(label)}</div>
        <div class="mg-card-value{trend_class}">{escape(value)}</div>
        {badge_html}{detail_html}
    </div>
    """


def action_html(recommendation):
    tone = ACTION_TONES[recommendation["severity"]]
    return f"""
    <div class="mg-action mg-{tone}">
        <div class="mg-action-heading">
            <strong>{escape(recommendation['action'])}</strong>
            <span class="mg-badge">{escape(recommendation['severity'].upper())} SEVERITY</span>
        </div>
        <p>{escape(recommendation['reason'])}</p>
    </div>
    """


def health_trajectory(measurements, replay_time=None):
    plot = measurements[["timestamp", "smoothed_health_score", "smoothed_health_state"]]
    bands = pd.DataFrame([
        {"lower": 0, "upper": CRITICAL_MAX_HEALTH_SCORE, "color": "#FBE9EB"},
        {"lower": CRITICAL_MAX_HEALTH_SCORE, "upper": NORMAL_MIN_HEALTH_SCORE, "color": "#FFF4E0"},
        {"lower": NORMAL_MIN_HEALTH_SCORE, "upper": 100, "color": "#E9F5ED"},
    ])
    thresholds = pd.DataFrame([
        {"score": CRITICAL_MAX_HEALTH_SCORE, "color": "#A9313D"},
        {"score": NORMAL_MIN_HEALTH_SCORE, "color": "#218059"},
    ])
    zones = alt.Chart(bands).mark_rect().encode(
        y=alt.Y("lower:Q", scale=alt.Scale(domain=[0, 100]), title="Smoothed health / 100"),
        y2="upper:Q",
        color=alt.Color("color:N", scale=None, legend=None),
    )
    boundaries = alt.Chart(thresholds).mark_rule(strokeDash=[4, 4]).encode(
        y="score:Q", color=alt.Color("color:N", scale=None, legend=None)
    )
    x = alt.X("timestamp:T", title=None, axis=alt.Axis(labelOverlap=True))
    base = alt.Chart(plot).encode(x=x, y="smoothed_health_score:Q")
    curve = base.mark_line(color="#086C73", strokeWidth=2, point=len(plot) == 1, clip=True)
    hover = alt.selection_point(fields=["timestamp"], nearest=True, on="pointerover", empty=False)
    observation = base.mark_point(filled=True, color="#086C73", size=60, aria=False).encode(
        opacity=alt.condition(hover, alt.value(1), alt.value(0)),
        tooltip=[
            alt.Tooltip("timestamp:T", title="Measurement", format="%Y-%m-%d %H:%M:%S"),
            alt.Tooltip("smoothed_health_score:Q", title="Smoothed health", format=".2f"),
            alt.Tooltip("smoothed_health_state:N", title="Health state"),
        ],
    ).add_params(hover)
    chart = zones + boundaries + curve + observation
    if replay_time is not None:
        cursor = alt.Chart(pd.DataFrame({"timestamp": [replay_time]})).mark_rule(
            color="#223D50", strokeDash=[3, 3], strokeWidth=1.5
        ).encode(x=x)
        chart = chart + cursor
    else:
        chart = chart.interactive(bind_y=False)
    return chart.properties(height=300)


def driver_bars(deviations):
    limit = max(1.0, deviations["deviation"].abs().max())
    return alt.Chart(deviations).mark_bar(cornerRadiusEnd=3, size=17).encode(
        y=alt.Y("feature:N", title=None, sort=deviations["feature"].tolist()),
        x=alt.X(
            "deviation:Q", title="Scaled deviation from healthy median",
            scale=alt.Scale(domain=[-limit, limit]),
            axis=alt.Axis(format=".2~g"),
        ),
        color=alt.condition("datum.deviation >= 0", alt.value("#956100"), alt.value("#547892")),
        tooltip=[
            alt.Tooltip("feature:N", title="Feature"),
            alt.Tooltip("deviation:Q", title="Scaled deviation", format="+.2f"),
            alt.Tooltip("value:Q", title="Latest value", format=".5g"),
            alt.Tooltip("healthy_reference:Q", title="Healthy median", format=".5g"),
        ],
    ).properties(height=125)

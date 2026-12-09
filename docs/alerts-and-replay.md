# Alerts and replay

MachineGuard persists operational alerts per bearing and can reconstruct them
during historical playback. [Back to MachineGuard](../README.md)

## Alert lifecycle

Bearing 4 uses the smoothed health state. Bearings 1–3 use their own anomaly
flags for warning-only alerts. See [fleet monitoring](fleet-monitoring.md).

| Observations | Effect |
| --- | --- |
| Three consecutive `DEGRADING` or `CRITICAL` readings | Confirm a warning when no alert is open, unless a critical confirmation occurs at the same time. |
| Three consecutive `CRITICAL` readings | Confirm a critical alert directly or close an active warning and open its escalation at the same timestamp. |
| Three consecutive `NORMAL` readings | Close the active alert. |
| Missing state or a gap over 20 minutes | Reset pending streaks as applicable. An active alert stays open across the gap. |

An active alert keeps its highest confirmed severity until it closes. Alert
sync reconciles scored history per bearing. The database key
`(bearing_id, started_at)` prevents duplicate confirmations and the sync can
fill a previously open alert's closure time. Run the sync explicitly after
scoring, or use fleet preparation, which runs it for each selected bearing.

```bash
python -m machineguard.database.alerts --bearing-id 1
```

The recorded Bearing 4 history produced **9 warnings, 1 critical alert, and
1 escalation**. The critical alert was the escalation and stayed open through
the final measurement. [Offline evaluation](health-and-evaluation.md#historical-evaluation)
counts qualifying streaks, so its episode totals differ from saved alerts.

## Causal replay

Replay uses the selected bearing's history through the current observation.
Play, pause, change playback speed, or jump to an observation. Health,
features, and alert confirmations are evaluated using the data available at
the cursor. A future recovery or escalation appears only after the cursor
reaches it.

Replay is read-only. Alerts are reconstructed in memory and replay writes
nothing to PostgreSQL. Switching bearings resets the playback cursor and
starts a new bearing-specific snapshot. The current fleet summary is hidden
during replay so it cannot reveal later observations.

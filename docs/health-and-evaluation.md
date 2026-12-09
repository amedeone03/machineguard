# Health and evaluation

This guide describes the calibration and historical evaluation for the
Bearing 4 X-axis in IMS Set 1. [Back to MachineGuard](../README.md)

## Features and anomaly score

Each observation is summarized by RMS, standard deviation, peak, crest factor,
kurtosis, dominant frequency, and spectral energy. The scaler and serving
Isolation Forest are fitted on the 969 observations before midnight on
November 15, 2003. The baseline assumes these observations are healthy. Scores
strictly below the healthy 5th-percentile score (approximately −0.06108 for
the serving run) are flagged as anomalous.

## Health, trend, and decision support

The health index maps the raw score linearly to a clipped 0–100 scale. The
degraded reference is the 5th percentile of anomaly scores in the final 24
hours. The healthy reference is the 95th percentile in the assumed-healthy
window. The state boundaries use the unrounded calibrated score.

| State | Health boundary | Calibration |
| --- | --- | --- |
| NORMAL | ≥ 53.41736042815209 | 10th percentile of the assumed-healthy window |
| DEGRADING | Between the two boundaries | Intermediate calibrated scores |
| CRITICAL | ≤ 4.99044599579997 | 90th percentile of the final 24 hours |

Operational health uses a trailing 45-minute median. A historical linear fit
over up to 24 hours of smoothed health yields a rate in health points per 24
hours, with at least 12 hours of usable history. The trend labels are
`STABLE`, `DEGRADING`, and `RAPIDLY_DEGRADING`.

Feature explanations rank deviations from the healthy training baseline.
Maintenance recommendations use smoothed health state and trend to choose
continued monitoring, a scheduled inspection, inspection within 24 hours,
or replacement. Feature deviations and [experimental RUL](experimental-rul.md)
can add context. These rules are decision support without industrial validation.

## Historical evaluation

The offline evaluator confirms a warning after three consecutive `DEGRADING`
or `CRITICAL` observations. A critical episode requires three consecutive
`CRITICAL` observations. A nonqualifying or missing state, or a gap over
20 minutes, breaks the corresponding streak. Episodes count at confirmation.
Warnings confirmed before the healthy cutoff count as assumed-healthy warnings.

| Bearing 4, smoothed history | Observed result |
| --- | --- |
| First sustained warning after the healthy cutoff | Nov 17, 2003 at 10:32:30 (205.12 h lead) |
| First sustained critical after the cutoff | Nov 19, 2003 at 11:16:07 (156.40 h lead) |
| Final recorded measurement | Nov 25, 2003 at 23:39:56 (0.95/100, CRITICAL) |
| Offline warning episodes | 23 total, 3 during the assumed-healthy window |
| Post-cutoff observations in DEGRADING or CRITICAL | 834 of 1,187 (70.26%) |
| Adjacent health-state changes | 400 raw, 94 smoothed |

Lead time is the interval from confirmation to the final recorded measurement.
The time of physical failure is unknown. The post-cutoff fraction describes
observations in a warning state. The offline count splits intermittent
streaks, while [operational alerts](alerts-and-replay.md) track open events
through recovery or escalation.

From the repository root with a local serving run available:

```bash
python -m machineguard.evaluation
```

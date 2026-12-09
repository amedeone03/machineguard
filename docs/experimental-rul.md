# Experimental RUL

MachineGuard's remaining useful life (RUL) prototype estimates time until
Bearing 4's smoothed health reaches the calibrated critical boundary.
[Back to MachineGuard](../README.md)

## Method and availability

The estimator fits a local line to smoothed health over a trailing 12-hour
window. It only forecasts when the current state is `DEGRADING`. The fit
requires at least three distinct timestamps spanning six hours or more,
varying scores, a negative slope, and an R² of at least 0.5. Gaps over six
hours between valid scores break the fit history. The projected crossing
must be in the future and no farther ahead than the observed fit span.

The threshold crossing is a degradation horizon tied to a specific health
calibration. Physical failure time is unknown. Maintenance actions use health
state and trend. When available, experimental RUL adds context to the
recommendation.

## Historical evaluation

The following errors use the final recorded measurement as the reference
endpoint.

| Metric | Bearing 4 X-axis result |
| --- | --- |
| Forecast coverage | 21 of 2,156 measurements (0.97%) |
| Mean absolute error | 183.35 h |
| Median absolute error | 183.78 h |
| Signed bias | −183.35 h (estimates were early on average) |
| Final recorded measurement | RUL unavailable |

The prototype has low coverage and poor historical accuracy on this
recording, with no industrial validation.

From the repository root with a local serving run available:

```bash
python -m machineguard.evaluation.rul_metrics
```

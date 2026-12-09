# Fleet monitoring

The fleet groups four real bearings from one NASA IMS Set 1 recording.
This guide describes their data, model scope, and dashboard behavior.
[Back to MachineGuard](../README.md)

## Bearing catalog

Each bearing has 2,156 measurements. Channel indices refer to the zero-based
X-axis column in each snapshot.

| Bearing | Database ID | X channel | Documented end-of-test defect |
| --- | ---: | ---: | --- |
| Bearing 1 | 2 | 0 | No equivalent label documented |
| Bearing 2 | 3 | 2 | No equivalent label documented |
| Bearing 3 | 4 | 4 | Inner race |
| Bearing 4 | 1 | 6 | Rolling element |

The documented defects are end-of-test findings. See the bundled IMS data
readme in the [NASA IMS Bearings archive](https://data.nasa.gov/dataset/ims-bearings).

## Model and calibration scope

Each bearing uses its own scaler and healthy-only Isolation Forest. The raw
anomaly score and threshold are relative to that bearing's model. Comparing
raw scores across bearings does not establish a shared severity scale.

Bearing 4 retains the original calibration, including health states, trend,
feature explanations, recommendations, experimental RUL, and critical alerts.
Bearings 1–3 have anomaly scores, flags, and warning-only alerts. Calibrated
fields are unavailable for those bearings. Live prediction serves Bearing 4.

## Fleet view and bearing selection

The fleet sorts by urgency. Critical alerts or health states come first,
followed by warning alerts, degrading health, or a flag for an asset without
calibrated health. Normal or within-baseline assets follow, with unscored
assets last. Ties use lower calibrated health first, missing health last, and
database ID as the final tiebreaker.

The sidebar selects one bearing for its history, alerts, and diagnostics.
History and alert API routes default to Bearing 4 (database ID `1`) and can
take a different bearing ID. Replay runs against the selected bearing and
resets when selection changes. See [full-fleet setup](deployment.md#prepare-the-fleet).

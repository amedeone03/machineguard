# MachineGuard

Production-oriented predictive maintenance system for bearing anomaly detection using vibration signals, machine learning, MLflow, FastAPI, Streamlit, Docker, and AWS.

![MachineGuard demo](docs/machineguard-demo.gif)

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.14-blue">
  <img src="https://img.shields.io/badge/FastAPI-API-009688">
  <img src="https://img.shields.io/badge/MLflow-Tracking-0194E2">
  <img src="https://img.shields.io/badge/AWS-ECS%20%7C%20RDS%20%7C%20S3-orange">
  <img src="https://img.shields.io/badge/CI%2FCD-GitHub%20Actions-black">
</p>

---

## Overview

MachineGuard is an end-to-end **predictive maintenance and MLOps platform** built on the NASA IMS Bearing Dataset.

The system transforms raw vibration signals into engineered condition-monitoring features, detects abnormal machine behaviour with an Isolation Forest model, stores historical predictions in PostgreSQL, and exposes the results through a deployed monitoring dashboard.

The project covers the complete machine-learning lifecycle:

```text
Raw vibration data
→ signal processing
→ feature extraction
→ anomaly detection
→ MLflow tracking
→ PostgreSQL persistence
→ FastAPI inference
→ Streamlit monitoring
→ Docker
→ AWS deployment
→ automated CI/CD
```

---

## Why this project matters

MachineGuard is not only a machine-learning experiment.

It was designed as a complete production-oriented ML system, with particular focus on:

- processing real industrial sensor data
- separating training and inference
- avoiding leakage when defining healthy training data
- experiment and artifact tracking
- database-backed monitoring
- API-based model serving
- containerized deployment
- cloud networking
- secrets and IAM management
- automated testing
- automated deployment

This makes the project closer to a real MLOps workflow than a standalone notebook-based model.

---

## Current deployment

| Metric | Value |
|---|---:|
| Measurements processed | 2,156 |
| Anomalous measurements | 826 |
| Anomaly rate | 38.3% |
| Minimum anomaly score | -0.2618 |
| Model | Isolation Forest |
| Database | PostgreSQL / Amazon RDS |
| Deployment | AWS ECS |
| CI/CD | GitHub Actions |

---

## Demo

The demo above shows an earlier version of MachineGuard running end-to-end on
AWS. The current [dashboard can be run locally](#running-locally).

It includes:

- production dashboard
- API connectivity
- current bearing health
- historical RMS evolution
- anomaly-score evolution
- period-level statistics
- live anomaly prediction

The dashboard is served through an AWS Application Load Balancer and communicates with the FastAPI backend for both historical monitoring and live inference.

---
## Architecture

```mermaid
flowchart TD

    User[Browser]

    ALB[Application Load Balancer]

    Dashboard[Streamlit Dashboard<br/>Amazon ECS]

    API[FastAPI Service<br/>Amazon ECS]

    MLflow[MLflow Server<br/>Amazon ECS]

    RDS[(Amazon RDS<br/>PostgreSQL)]

    S3[(Amazon S3<br/>MLflow Artifacts)]

    ECR[Amazon ECR<br/>Docker Images]

    GitHub[GitHub Actions]

    User --> ALB

    ALB -->|Dashboard traffic| Dashboard
    ALB -->|API routes| API

    GitHub --> ECR
    ECR --> Dashboard
    ECR --> API
    ECR --> MLflow

    Dashboard --> API

    API --> RDS
    API --> MLflow

    MLflow --> RDS
    MLflow --> S3
```

The system has one public entry point through the Application Load Balancer.

---

## Key engineering decisions

### Healthy-only model training

The anomaly detector is trained only on an initial time period assumed to represent healthy bearing behaviour.

This prevents degraded observations from contaminating the definition of normal operating conditions.

### Custom anomaly threshold

Instead of using only the default Isolation Forest classification boundary, MachineGuard derives a threshold from the distribution of anomaly scores in healthy data.

This provides a more interpretable decision boundary for the specific dataset.

### API-first dashboard architecture

The Streamlit dashboard does not access the production database directly.

Historical data is retrieved through FastAPI:

```text
Streamlit
    ↓
GET /measurements
    ↓
FastAPI
    ↓
Amazon RDS
```

Live predictions follow:

```text
Streamlit
    ↓
POST /predict
    ↓
FastAPI
    ↓
MLflow model
```

This keeps the presentation layer separated from persistence and model-serving logic.

### Immutable deployment images

Docker images are tagged using the Git commit SHA in addition to `latest`.

This makes each deployment traceable to an exact repository revision.

### OIDC-based AWS authentication

GitHub Actions authenticates to AWS using OpenID Connect.

No permanent AWS access keys are stored in GitHub.

---

## Dataset

MachineGuard uses the **NASA IMS Bearing Dataset**, a run-to-failure vibration dataset collected by the Center for Intelligent Maintenance Systems.

The current implementation focuses on:

```text
IMS Set 1
Bearing 4
X-axis vibration
```

Each raw observation contains:

- 20,480 vibration samples
- 20 kHz sampling frequency
- measurements from multiple bearings and channels
- timestamped files collected throughout the experiment

The experiment covers:

```text
2003-10-22 → 2003-11-25
```

Bearing 4 eventually developed a **roller defect**, making this sequence useful for studying progressive mechanical degradation.

---

## Signal processing

Each raw vibration file is transformed into a compact feature vector.

### Time-domain features

MachineGuard extracts:

- RMS
- standard deviation
- peak amplitude
- crest factor
- kurtosis

### Frequency-domain features

The FFT spectrum is used to calculate:

- dominant frequency
- spectral energy

Each vibration file therefore becomes one structured measurement:

```text
timestamp
rms
std
peak
crest_factor
kurtosis
dominant_frequency
spectral_energy
```

This reduces a raw high-dimensional vibration signal into features suitable for machine learning, storage, and monitoring.

---

## Anomaly detection

The primary model is an **Isolation Forest**.

The healthy training period is defined using the cutoff:

```text
timestamp < 2003-11-15 00:00:00
```

This produces 969 samples for model training.

Before training, the features are standardized using `StandardScaler`.

Main model configuration:

```text
Model: Isolation Forest
n_estimators: 200
contamination: auto
random_state: 42
```

The custom anomaly threshold is:

```text
-0.06108184766069839
```

The threshold corresponds to the lower tail of healthy anomaly scores.

A measurement is considered anomalous when:

```text
anomaly_score < threshold
```

Example healthy observation:

```text
anomaly_score = -0.0143
anomaly = false
```

Example degraded observation:

```text
anomaly_score = -0.2136
anomaly = true
```

This gives the system both:

- a continuous anomaly score
- a binary anomaly flag

### Bearing health score

The dashboard derives a 0–100 health score from each stored anomaly score. Its
current calibration comes from rescoring the 2,156 rows in
`data/processed/ims_set1_bearing4_x_features.csv` with the serving Isolation
Forest and scaler from MLflow run `f56d7424b48e42ee80d7e0e66dc6ebbf`.

| Health score | Anomaly score | Reference observations |
| --- | ---: | --- |
| 0 | -0.22016255547240313 | 5th percentile of the 39 observations in the 24 hours ending at the last measurement (2003-11-25 23:39:56) |
| 100 | 0.13465645964755527 | 95th percentile of the 969 assumed-healthy observations before 2003-11-15 |

The dashboard linearly interpolates between the references and clamps scores
outside them to 0 or 100. These percentiles reduce the influence of individual
extremes. The fixed references keep the score comparable across date filters.
The anomaly threshold maps to about 44.83 and continues to control the anomaly
flag independently. Unscored measurements have no health score.

This scale describes the model's output for this bearing and experiment.
Recalibrate the references if the anomaly model or monitored population changes.

### Bearing health states

The dashboard derives a raw `health_state` for each scored historical
measurement using its unrounded `health_score`.

| State | Health-score rule | Reference |
| --- | --- | --- |
| `NORMAL` | 53.41736042815209 or higher | 10th percentile of the 969 assumed-healthy training observations |
| `DEGRADING` | Strictly between the boundaries | Below the healthy reference and above the severe-degradation reference |
| `CRITICAL` | 4.99044599579997 or lower | 90th percentile of the final 39 observations in the last 24 hours |

The boundaries classify about 90% of the training observations as `NORMAL`
and 35 of 39 final-day readings as `CRITICAL`. The anomaly threshold maps to
44.83, inside `DEGRADING`. The API still sets the anomaly flag only when the
raw anomaly score is strictly below its existing threshold.

The post-cutoff scores overlap the training distribution, so these states
describe individual observations from this model and bearing. A state can
change from one measurement to the next.

### Smoothed bearing health

For each scored measurement at time `t`, `smoothed_health_score` is the median
of scored observations in `(t − 45 minutes, t]` through that measurement.
The dashboard classifies the unrounded median with the same state thresholds.
The 45-minute window usually contains five readings spanning 40 minutes at the
median 10-minute cadence. A single scored reading is enough to start the window
or resume after a gap. Missing scores are excluded from the median, and an
unscored row has no smoothed score or state.

The current panel shows the latest smoothed score and state across the full
dataset, independently of date filters. Both metrics show `N/A` if the latest
measurement is unscored. Recent measurements shows the raw and smoothed scores
and states together.

Across all 2,156 historical observations, the trailing median reduced adjacent
state changes from 400 to 94. The first three-reading degradation episode on
November 17 was visible immediately after a gap. In a later episode that day
with readings every 10 minutes, the median crossed into `DEGRADING` 20 minutes
after the raw score. The observed delay depends on the cadence, prior readings,
and how far the scores move across the boundary.

### Degradation trend

For each measurement, the dashboard fits a straight line to smoothed health
scores in the trailing 24 hours, using elapsed hours as the predictor. The
fitted slope is in health points per hour. Multiplying it by 24 gives the
displayed rate in health points per 24 hours.

The fit uses scored readings through the current measurement. It needs at
least two distinct timestamps spanning at least 12 hours and starts a new
segment after any gap greater than 12 hours between valid readings. An unscored
current row or a window with insufficient coverage displays `N/A`.

| Trend | Health change per 24 h | Calibration reference |
| --- | --- | --- |
| `STABLE` | Above −20.0765 | Small declines, flat trajectories, and positive slopes |
| `DEGRADING` | From above −47.0214 through −20.0765 | 10th percentile of fitted rates in the assumed-healthy window |
| `RAPIDLY_DEGRADING` | −47.0214 or below | 2.5th percentile of fitted rates after the healthy cutoff |

The displayed boundaries are rounded. The 24-hour fit had a median absolute
change of 0.23 points per 24 hours between adjacent valid rates, compared with
0.92 for a 12-hour fit and 2.91 for a 6-hour fit. With the selected window,
1,534 of the 2,156 historical rows have a rate. The final reading was `CRITICAL`
at 0.95/100 and its trend was `STABLE` at −5.78 points per 24 hours. Health
state describes the current score, while trend describes its recent direction.

### Historical early-detection evaluation

Run the evaluation against the saved serving model and the committed feature
CSV. This command uses local MLflow, reads the CSV, and writes a JSON report to
standard output. It does not need FastAPI or PostgreSQL. Omit `--run-id` to
evaluate the latest finished serving run.

```bash
MLFLOW_TRACKING_URI=http://127.0.0.1:5001 \
  python -m machineguard.evaluation --run-id f56d7424b48e42ee80d7e0e66dc6ebbf
```

A warning is `DEGRADING` or `CRITICAL`. A critical episode requires `CRITICAL`
throughout. Each episode is counted once, at the third consecutive qualifying
reading, usually about 20 minutes after the first at the median 10-minute
cadence. A nonqualifying or missing state ends the streak, as does a gap over
20 minutes. The gap limit allows one missed nominal interval. Three readings
produced three assumed-healthy warning episodes versus four with two readings,
and confirmed the first warning and critical state 30 minutes earlier than a
six-reading rule on this run.

The assumed-healthy period ends at midnight on 2003-11-15. An episode confirmed
before that cutoff counts as a false warning for this evaluation. A qualifying
sequence that crosses the cutoff is assigned by its confirmation timestamp,
and an already confirmed episode does not reconfirm at the cutoff. Lead time
is measured from the first confirmation at or after the cutoff to the final
recorded measurement. The raw and smoothed sustained-warning times use the
same rule. The detection fraction counts post-cutoff scored rows in `DEGRADING`
or `CRITICAL` and divides by all scored post-cutoff rows.

| Metric | IMS Set 1, Bearing 4 X-axis |
| --- | --- |
| First raw warning observation at or after cutoff, before persistence | 2003-11-15 09:08:46 |
| First sustained warning, raw and smoothed | 2003-11-17 10:32:30 |
| Smoothing delay for first sustained warning | 0 minutes |
| First sustained critical, smoothed | 2003-11-19 11:16:07 |
| Final recorded measurement | 2003-11-25 23:39:56 |
| Sustained warning lead time | 205.12 hours |
| Sustained critical lead time | 156.40 hours |
| Smoothed warning episodes | 23 total, 3 confirmed during the assumed-healthy period |
| Smoothed post-cutoff detection fraction | 70.26% (834 of 1,187 scored rows) |

This evaluation does not reproduce a 48-hour lead. The endpoint is the last
recorded measurement. The precise time of physical failure is unavailable for
this comparison. The healthy cutoff is an assumption, and the post-cutoff
fraction describes observations rather than elapsed time or detection recall.
Results describe a single run used in the existing model calibration.

### Experimental remaining useful life

The dashboard fits a straight line to smoothed health scores in the trailing
12 hours through the current measurement. If the fitted line is
`health = fitted_now + slope × elapsed_hours`, with elapsed hours measured
from the current timestamp, the forecast is
`rul_hours = (4.99044599579997 − fitted_now) / slope`. The predicted timestamp
is the current timestamp plus `rul_hours`.

The target is the existing `CRITICAL` boundary. It marks severe degradation
above the scale's clipping floor. In this history the smoothed score reached
zero on 293 readings, while the final reading was 0.95. The threshold is an
operational proxy for end-of-run. It was reached several days before recording
ended, and the precise time of physical failure is unavailable for comparison.

An estimate requires current `DEGRADING` health and at least three distinct,
scored timestamps spanning six hours or more. Gaps over six hours between
scored readings restart the fit. The line must slope downward with `R² ≥ 0.5`,
and the crossing must lie in the future within the span of observed data.
Flat, improving, noisy, short, or already-critical histories display `N/A`.

Every fit uses only the smoothed readings through its forecast timestamp. The
fitter receives no final timestamp. The evaluator introduces that timestamp
afterward to calculate actual remaining time and errors. The existing health
calibration and `CRITICAL` boundary were derived retrospectively from this
same run, so this is not an out-of-sample validation.

With local MLflow running, use the saved serving run to reproduce the report.
The optional `--predictions-csv` argument writes each forecast and its error.

```bash
MLFLOW_TRACKING_URI=http://127.0.0.1:5001 \
  python -m machineguard.evaluation.rul_metrics \
  --run-id f56d7424b48e42ee80d7e0e66dc6ebbf
```

| Metric | IMS Set 1, Bearing 4 X-axis |
| --- | --- |
| First available forecast | 2003-11-17 22:32:30 |
| Last available forecast | 2003-11-18 01:52:30 |
| Coverage | 0.97% (21 of 2,156 measurements) |
| Final recorded measurement | 2003-11-25 23:39:56, RUL unavailable |
| Mean absolute error to final recorded measurement | 183.35 hours |
| Median absolute error | 183.78 hours |
| Signed bias (predicted minus actual) | −183.35 hours |

The forecasts consistently predicted an endpoint much earlier than the final
recorded measurement. This experimental, run-specific estimate has low coverage
and poor end-of-run accuracy. It has not been validated across bearings or machines.

### Deviation from the healthy feature baseline

The dashboard compares the latest measurement in the full dataset with the
969 assumed-healthy training observations before `2003-11-15 00:00:00`. It
shows the three largest absolute standardized deviations. The sign indicates
whether the latest value is above or below the healthy median. These scores
describe feature-level departures independently of the Isolation Forest's
internal scoring and tree paths.

For each feature, divide `value − healthy median` by `1.4826 × MAD`, where
MAD is the median absolute distance from the healthy median. The median and
MAD limit the influence of tail observations. For example, healthy RMS has a
standard deviation of 0.01082 and a scaled MAD of 0.00231. When scaled MAD is
at or below `sqrt(machine epsilon) × max(1, |healthy median|)`, the calculation
tries `IQR / 1.349` with the same guard. If neither scale clears the guard, the
dashboard shows the raw comparison and leaves the feature out of the ranking.
Missing values are skipped.

| Feature | Healthy median | Scale |
| --- | ---: | ---: |
| RMS | 0.135873 | 0.002306 |
| Standard deviation | 0.073656 | 0.003965 |
| Peak | 0.520000 | 0.072647 |
| Crest factor | 3.882343 | 0.452965 |
| Kurtosis | 4.110584 | 0.421748 |
| Dominant frequency | 987.304688 Hz | Unavailable |
| Spectral energy | 1,137,769.44 | 121,294.78 |

Dominant frequency is concentrated in one FFT bin for 752 of the 969 healthy
readings, so both robust spreads are zero. At the final reading it was
3,859.38 Hz, a raw shift of +2,872.07 Hz. The six remaining features all use
scaled MAD on this dataset.

To reproduce the packaged reference from the committed feature CSV, run this
command from the repository root. It prints the baseline JSON.

```bash
python -m machineguard.models.explain
```

The reference describes IMS Set 1, Bearing 4, X-axis. Correlated features can
rank together, and very large values can reflect a narrow baseline spread as
well as a large physical change. Rebuild the reference for a different bearing
or training population.

### Maintenance recommendations

The dashboard derives a recommendation for the latest measurement from the
smoothed health state and the 24-hour degradation trend. Smoothed health sets
the default action. Rapid decline escalates the action for degraded health.

| Smoothed health | Degradation trend | Recommended action | Severity |
| --- | --- | --- | --- |
| `NORMAL` | Any or unavailable | Continue monitoring | Low |
| `DEGRADING` | Stable, degrading, or unavailable | Schedule inspection | Medium |
| `DEGRADING` | Rapidly degrading | Inspect within 24 hours | High |
| `CRITICAL` | Stable, degrading, or unavailable | Inspect within 24 hours | High |
| `CRITICAL` | Rapidly degrading | Replacement recommended | Critical |

The reason can include the experimental RUL and up to two feature deviations
from the healthy baseline. Both provide context. Neither affects the action
or severity. The current RUL estimator returns estimates only in the
`DEGRADING` state. An unscored latest measurement has no recommendation.

| Historical measurement | Smoothed health / trend | Experimental RUL | Recommended action |
| --- | --- | ---: | --- |
| 2003-10-31 02:49:46 | `NORMAL` / unavailable | — | Continue monitoring |
| 2003-11-17 10:32:30 | `DEGRADING` / unavailable | — | Schedule inspection |
| 2003-11-17 22:52:30 | `DEGRADING` / `RAPIDLY_DEGRADING` | 8.25 h | Inspect within 24 hours |
| 2003-11-25 23:39:56 | `CRITICAL` / `STABLE` | — | Inspect within 24 hours |

These are decision-support rules based on MachineGuard's calibrated indicators.
The inspection interval is a policy choice, and the rules have not been
validated for industrial use. The historical run contained no reading with
both `CRITICAL` health and a `RAPIDLY_DEGRADING` trend, so it produced no
replacement recommendation.

### Live Replay

Turn on **Live Replay** in the Streamlit sidebar to simulate the arrival of the
historical NASA IMS measurements. Start / Resume advances one observation at a
time, Pause holds the current observation, and Reset returns to the first
observation. Use **Jump to observation** to inspect a point directly. Playback
stops on the final measurement. Turn off the sidebar toggle to return to the
historical dashboard and its date filters.

Speed controls target one observation every 2 seconds at `1x`, 0.4 seconds at
`5x`, and 0.1 seconds at `20x`. These speeds compress the original sampling
cadence and gaps. Timestamp-based calculations still use the original times,
and slower dashboard renders can reduce the effective playback speed.

Replay takes a read-only session snapshot from `GET /measurements` through the
same local API as the historical dashboard. The existing calculations for
smoothing, trend, and experimental RUL use only each observation's history.
The dashboard then renders only the snapshot prefix through the replay cursor,
including charts, feature deviations, and recommendations. Historical date
filters and the live prediction form are inactive in replay. The simulation
uses the saved measurements and makes no database writes.

### Operational alerts

Alerts use the smoothed health state and the evaluation's persistence rule.
The third consecutive `DEGRADING` or `CRITICAL` reading confirms `WARNING`.
Three `CRITICAL` readings confirm `CRITICAL` directly or close an active warning
and start its escalation at the same timestamp. Further abnormal readings
keep the active alert open at its highest confirmed severity. Three consecutive
`NORMAL` readings close it. Missing states and gaps over 20 minutes break a
pending streak. An open alert stays open until observed recovery or escalation.

On an existing local database, apply the additive migration once. Fresh Compose
databases apply it during initialization. Then sync after scoring measurements
using the local database environment from [Running locally](#running-locally).

```bash
docker compose exec -T postgres psql -v ON_ERROR_STOP=1 -U machineguard -d machineguard \
  < src/machineguard/database/alerts.sql
python -m machineguard.database.alerts --bearing-id 1
```

The sync reads scored history and saves confirmations and closures in PostgreSQL.
The bearing and confirmation timestamp form the unique key. Rerunning the
command can close an existing alert without adding a duplicate. Run it explicitly
after new scores arrive. The command assumes scored history stays in place and
preserves saved events across rescoring. The historical dashboard reads the ten
latest saved alerts. Replay derives its own alerts from the visible prefix, so
future confirmations and closures only appear when the cursor reaches them.

The demo bearing produced nine warnings, one critical alert, and one escalation.
The first warning confirmed on 2003-10-22 at 12:39:13 during the assumed-healthy
period. The first critical alert confirmed on 2003-11-19 at 11:16:07 and stayed
open through the final recorded measurement. Alerts are displayed locally.
Acknowledgement and external delivery, such as optional AWS SNS or email, are
future work.

### Model benchmarking

Isolation Forest, RBF One-Class SVM (`gamma="scale"`, `nu=0.05`), and novelty
LOF (20 neighbors) share the same seven features and `StandardScaler` fitted to
the 969 observations before `2003-11-15 00:00:00`. Each detector uses its own
healthy-score 5th percentile and flags scores strictly below it. The benchmark
uses LOF's fitted training factors for calibration and its novelty scores for
the 1,187 unseen rows. [scikit-learn novelty detection guide](https://scikit-learn.org/stable/modules/outlier_detection)

Raw flags use the existing three-reading warning rule and 20-minute gap limit.
Lead time runs to the final recorded measurement. Coverage is the share of
post-cutoff observations flagged. Flag changes count flips between adjacent
observations across the run.

| Model | First warning (2003) | Lead | False / total warnings | Coverage | Flag changes | Mean scoring time |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Isolation Forest | Nov 17 21:02:30 | 194.62 h | 4 / 23 | 65.46% | 135 | 0.00819 ms/row |
| One-Class SVM | Nov 15 12:58:46 | 250.69 h | 1 / 27 | 76.16% | 185 | 0.00191 ms/row |
| LOF | Nov 17 13:22:30 | 202.29 h | 0 / 29 | 73.29% | 171 | 0.00269 ms/row |

One-Class SVM led on measured lead, coverage, and latency. LOF had the fewest
assumed-healthy warning episodes, and Isolation Forest switched flags least.
The first SVM warning lasted exactly three readings. Isolation Forest stays
deployed while candidates await independent validation and calibration into
the downstream health pipeline. This comparison uses one bearing, counts
healthy warnings on fitted data, and treats the cutoff as a time boundary.
Timing is one local batch pass, excluding scaling and serialization. Critical
states and smoothing delay require a shared health calibration and are outside
this comparison.

Run the benchmark from the repository root with local MLflow running. It creates
one run per candidate in `machineguard-anomaly-benchmark`, with a common batch
tag, dataset fingerprint, model parameters, metrics, and a compressed detector
and scaler bundle. Use `--no-mlflow` for offline execution.

```bash
MLFLOW_TRACKING_URI=http://127.0.0.1:5001 \
  python -m machineguard.benchmark.run --output-json benchmark-results.json
```

### Fleet monitoring

The fleet uses four real X-axis channels from NASA IMS Set 1. Bearing 4 retains
its original database ID and serving model. Each added bearing uses an independent
healthy-only Isolation Forest and scaler fitted with the shared feature pipeline,
with its own healthy 5th-percentile score threshold.

| Bearing | Database ID | Zero-based X channel | Set 1 documented defect |
| --- | ---: | ---: | --- |
| Bearing 1 | 2 | 0 | None reported |
| Bearing 2 | 3 | 2 | None reported |
| Bearing 3 | 4 | 4 | Inner race |
| Bearing 4 | 1 | 6 | Rolling element |

The documented defects describe end-of-test findings. The last measurement is
the recording endpoint. [NASA IMS dataset](https://data.nasa.gov/dataset/ims-bearings),
[Set 1 channel arrangement and test outcomes](https://www.mdpi.com/2076-3417/13/10/5977)

With the raw Set 1 archive extracted and the local database and alerts migration
ready, run the following using the database and MLflow environment in
[Running locally](#running-locally). An existing Bearing 4 history is preserved.
On a fresh database the command uses the committed Bearing 4 feature CSV and its
existing serving run. Repeated imports keep the same `(bearing_id, timestamp)`
rows and sync alerts per asset.

```bash
python -m machineguard.data.prepare_fleet --raw-dir data/raw/IMS/1st_test
```

`GET /bearings` summarizes the fleet. `GET /measurements` and `GET /alerts`
accept `?bearing_id=` and default to Bearing 4. Fleet rows sort critical first,
then warning, degrading, or flagged, then normal or within baseline, then unscored.
Ties sort by lower calibrated health, with missing health last, then database ID.
The sidebar selects one bearing for details. Replay starts a fresh snapshot and
cursor when selection changes. The current fleet summary is hidden during replay.

Bearing 4 retains its run-specific health calibration, trend, RUL, feature
explanations, and maintenance recommendations. Bearings 1–3 expose their own
anomaly scores and flags, with warning-only alerts using the existing persistence
rule. Calibrated fields display `N/A` for these bearings. The raw scores are
relative to each bearing's own model. Live `/predict` and its form serve Bearing 4.

---

## MLflow

MachineGuard uses **MLflow** for experiment tracking and model management.

The tracked inference pipeline contains:

- Isolation Forest model
- fitted `StandardScaler`
- anomaly threshold
- run metadata
- model parameters

The FastAPI service retrieves the latest completed model run and loads the corresponding artifacts.

In the AWS deployment:

```text
MLflow server
    ↓
Amazon RDS
    +
Amazon S3
```

Amazon RDS is used as the MLflow backend store, while S3 stores model artifacts.

MLflow itself runs as an ECS service.

---

## Database

MachineGuard uses PostgreSQL to persist:

- bearing metadata
- extracted signal features
- anomaly scores
- anomaly flags

The main application tables are:

```text
bearings
measurements
```

A measurement contains:

```text
timestamp
rms
std
peak
crest_factor
kurtosis
dominant_frequency
spectral_energy
anomaly_score
anomaly_flag
```

The production database runs on **Amazon RDS for PostgreSQL**.

The complete historical sequence currently contains:

```text
2,156 measurements
826 anomalous measurements
```

---

## FastAPI service

MachineGuard exposes model inference and historical measurements through FastAPI.

### Health check

```http
GET /health
```

Example response:

```json
{
  "status": "ok",
  "service": "machineguard"
}
```

### Historical measurements

```http
GET /measurements
```

Returns stored measurements together with:

- extracted features
- anomaly score
- anomaly flag

### Prediction

```http
POST /predict
```

Example request:

```json
{
  "rms": 0.063,
  "std": 0.063,
  "peak": 0.36,
  "crest_factor": 5.7,
  "kurtosis": 3.4,
  "dominant_frequency": 45.0,
  "spectral_energy": 100.0
}
```

The API returns the anomaly score and classification produced by the loaded model.

The inference pipeline is cached after the first load so repeated requests do not reload the MLflow model unnecessarily.

---

## Streamlit dashboard

The dashboard provides:

- current bearing condition
- live prediction
- anomaly-score visualization
- RMS trend visualization
- anomaly statistics
- date filtering
- recent measurements

The dashboard communicates entirely through the FastAPI service rather than directly accessing the production database.

---

## AWS deployment

The production architecture uses several AWS services.

### Amazon ECS

Three containerized services run on ECS:

```text
machineguard-api-service
machineguard-dashboard-service
machineguard-mlflow-service
```

### Amazon ECR

Docker images are stored in Amazon Elastic Container Registry.

The same MachineGuard image can run different components by using different ECS commands.

### Amazon RDS

PostgreSQL stores both:

- MachineGuard application data
- MLflow backend metadata

### Amazon S3

S3 stores MLflow artifacts such as trained models.

### Application Load Balancer

The ALB routes requests based on path.

```text
/health
/predict
/measurements
        → FastAPI

/docs*
/openapi.json
        → FastAPI

everything else
        → Streamlit
```

### Security groups

The ECS security group allows:

```text
5000 → internal ECS communication
8000 → Application Load Balancer
8501 → Application Load Balancer
```

The API and dashboard application ports are therefore not exposed directly to the internet.

---

## Containerization

MachineGuard is packaged using Docker.

The same application image is reused for multiple services.

### FastAPI

```bash
uvicorn machineguard.api.main:app \
  --host 0.0.0.0 \
  --port 8000
```

### Streamlit

```bash
streamlit run src/machineguard/dashboard/app.py \
  --server.address=0.0.0.0 \
  --server.port=8501
```

### MLflow

MLflow runs as a dedicated ECS service with:

- PostgreSQL backend store
- S3 artifact storage

This keeps deployment consistent while allowing the services to operate independently.

---

## CI/CD

MachineGuard uses GitHub Actions for both continuous integration and continuous deployment.

### Continuous integration

The test workflow runs the Python test suite automatically.

Current tests cover:

- FastAPI behaviour
- feature extraction
- time-domain processing
- frequency-domain processing

Current test result:

```text
14 passed
```

### Continuous deployment

Changes pushed to `main` trigger the deployment workflow.

```text
Checkout repository
      ↓
Authenticate to AWS using OIDC
      ↓
Build ARM64 Docker image
      ↓
Push image to Amazon ECR
      ↓
Render new API task definition
      ↓
Deploy FastAPI ECS service
      ↓
Render new dashboard task definition
      ↓
Deploy Streamlit ECS service
```

Each image is tagged with:

```text
latest
<git-commit-sha>
```

This makes deployments reproducible and traceable.

---

## Project structure

```text
machineguard/
├── .github/
│   └── workflows/
│       ├── deploy.yml
│       └── tests.yml
│
├── data/
│   ├── raw/
│   └── processed/
│
├── docs/
│   └── machineguard-demo.gif
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_feature_analysis.ipynb
│   └── 03_baseline_ml.ipynb
│
├── src/
│   └── machineguard/
│       ├── api/
│       │   └── main.py
│       │
│       ├── dashboard/
│       │   ├── app.py
│       │   ├── api_client.py
│       │   └── data.py
│       │
│       ├── data/
│       │   ├── ingestion.py
│       │   └── load_processed.py
│       │
│       ├── database/
│       │   ├── connection.py
│       │   └── schema.sql
│       │
│       ├── features/
│       │   ├── extraction.py
│       │   ├── frequency_domain.py
│       │   └── time_domain.py
│       │
│       └── models/
│           ├── inference.py
│           ├── score_history.py
│           └── train.py
│
├── tests/
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── README.md
```

---

## Running locally

### Clone the repository

```bash
git clone https://github.com/amedeone03/machineguard.git
cd machineguard
```

### Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e . pytest
```

### Start local PostgreSQL and MLflow

Run these commands from the repository root with Docker running. Creating the
SQLite file before starting Compose lets the bind mount work on a fresh checkout.

```bash
touch mlflow.db
mkdir -p mlartifacts
docker compose up -d postgres mlflow
docker compose exec -T postgres pg_isready -U machineguard -d machineguard
curl --fail http://127.0.0.1:5001/health
```

The PostgreSQL host port is `5433`, and the MLflow UI is available at
[127.0.0.1:5001](http://127.0.0.1:5001). If either readiness check fails while
the services start, rerun it before continuing.

### Configure the host API and prepare local data

```bash
export MLFLOW_TRACKING_URI=http://127.0.0.1:5001
export DB_HOST=127.0.0.1 DB_PORT=5433 DB_NAME=machineguard
export DB_USER=machineguard DB_PASSWORD=machineguard
```

The serving run uses `mlflow-artifacts:/` URIs. The HTTP tracking server serves
those artifacts from `mlartifacts/`. If `machineguard-isolation-forest-serving`
already has a finished run with the model, scaler, and threshold, reuse it.
On a fresh store or when those artifacts are missing, run the existing trainer
in the same shell to log them to the local server.

```bash
python -m machineguard.models.train
```

For a fresh local PostgreSQL volume, seed Bearing 4, import the feature CSV, and
backfill historical scores for the dashboard. Skip this step if the local
volume already contains scored measurements.

```bash
docker compose exec -T postgres psql -v ON_ERROR_STOP=1 -U machineguard -d machineguard <<'SQL'
INSERT INTO bearings (name, experiment, channel)
SELECT 'Bearing 4', 'IMS Set 1', 'X-axis'
WHERE NOT EXISTS (SELECT 1 FROM bearings);
SQL
python -m machineguard.data.load_processed
python -m machineguard.models.score_history
```

### Run FastAPI and Streamlit

Start the API in the shell with the exported settings. If it is already
running, restart it to pick up those settings. Restart it after retraining as
well, since it caches the loaded model.

```bash
python -m uvicorn machineguard.api.main:app --host 127.0.0.1 --port 8000
```

In a second terminal at the repository root, start Streamlit against the local
API and open [127.0.0.1:8501](http://127.0.0.1:8501).

```bash
source .venv/bin/activate
MACHINEGUARD_API_URL=http://127.0.0.1:8000 \
  python -m streamlit run src/machineguard/dashboard/app.py
```

To run the application containers instead of the two host processes, use
`docker compose up -d --build api dashboard` after preparing the local model and
data. The containers use Compose service names for their connections.

### Run tests

```bash
python -m pytest
```

---

## Technologies

| Area | Technologies |
|---|---|
| Machine learning | scikit-learn |
| Signal processing | NumPy, SciPy |
| Data processing | pandas |
| Model tracking | MLflow |
| API | FastAPI, Pydantic |
| Database | PostgreSQL, psycopg |
| Dashboard | Streamlit, Altair |
| Containers | Docker |
| Cloud | AWS ECS, ECR, RDS, S3, ALB |
| Security | IAM, Secrets Manager, OIDC |
| CI/CD | GitHub Actions |
| Testing | pytest |

---

## What I learned

Building MachineGuard required working across the full ML system rather than focusing only on model accuracy.

The project involved:

- understanding vibration data
- extracting physically meaningful features
- defining a healthy training regime
- designing an anomaly-detection pipeline
- tracking models and artifacts
- designing database schemas
- building REST APIs
- creating dashboards
- debugging Docker containers
- configuring AWS networking
- managing IAM permissions
- using Secrets Manager
- configuring ECS services and load balancing
- implementing GitHub Actions CI/CD
- debugging production deployment failures

The main challenge was integrating all these components into one reliable workflow.

---

## Future improvements

Possible extensions include:

- `NORMAL`, `DEGRADING`, and `CRITICAL` health stages
- Remaining Useful Life estimation
- additional NASA IMS bearings
- streaming sensor ingestion
- model-drift detection
- automated retraining
- CloudWatch alarms
- HTTPS and custom domain
- private ECS subnets
- ECS auto-scaling
- API pagination
- comparison with autoencoders
- richer operational alerting

---

## Status

**End-to-end system successfully deployed.**

MachineGuard currently supports the complete pipeline from raw vibration data to a cloud-hosted monitoring application with automated CI/CD.

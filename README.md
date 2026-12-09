# MachineGuard

MachineGuard is a predictive-maintenance platform for vibration monitoring. It
turns NASA IMS Set 1 recordings into per-bearing anomaly signals and presents
health, alerts, and maintenance decision support in a Streamlit fleet dashboard
backed by FastAPI, PostgreSQL, and MLflow. The full stack runs locally without AWS.

![MachineGuard demo showing an earlier single-bearing dashboard](docs/machineguard-demo.gif)

The recording shows an earlier single-bearing dashboard. The current version
opens with a fleet view and supports bearing selection. [Run it locally](#local-setup).

## Key results

- **Four real bearings, 2,156 measurements per bearing.** Each measurement starts
  with 20,480 vibration samples per X-axis channel. That is **44.2 million samples
  per bearing**, or 176.6 million across the four channels, yielding 8,624 feature rows.
- **205.12 hours of warning lead and 156.40 hours of critical lead** on the
  calibrated Bearing 4 history, measured to the last recorded measurement.
- **400 to 94 adjacent health-state changes** after trailing-median smoothing
  on Bearing 4. Replay uses only the history available at the cursor.
- **Three unsupervised detectors benchmarked** on the same features and cutoff.
  Isolation Forest remains the serving model.

## Architecture

```mermaid
flowchart LR
    IMS["NASA IMS Set 1"] --> Features["Time and frequency features"]
    Features --> Models["Per-bearing Isolation Forests"]
    Models --> DB[("PostgreSQL measurements and alerts")]
    Models --> Serving["MLflow serving experiment"]
    Features --> Bench["Offline detector benchmark"]
    Bench --> BenchRuns["MLflow benchmark experiment"]
    DB --> API["FastAPI history, alerts, fleet and prediction"]
    Serving --> API
    API --> UI["Streamlit fleet dashboard"]
    UI --> Analytics["Bearing 4 detail: health, trend, RUL, drivers and recommendations"]
    DB --> Alerts["Alert sync"]
    Alerts --> DB
    CI["GitHub Actions"] --> Verify["Ruff and pytest"]
    CI --> Deploy["Manual AWS deployment"]
```

## Product capabilities

- **Fleet overview and asset history.** Inspect anomaly scores, persisted alerts,
  vibration features, and calibration availability by bearing.
- **Bearing 4 condition assessment.** View smoothed health and state, degradation
  trend, health change per 24 hours, experimental RUL, and feature deviations
  relative to the healthy baseline.
- **Maintenance decision support.** Rules combine health state and trend with
  experimental RUL as supporting evidence when available. Feature deviations add
  context. The dashboard can recommend continued monitoring, scheduling an
  inspection, inspection within 24 hours, or replacement.
- **Causal, read-only replay.** Scrub through historical observations using
  playback controls. Replay derives alerts from the visible history.
- **Persistent operational alerts.** Three consecutive qualifying observations
  confirm a warning or critical alert. Gaps over 20 minutes break a pending
  streak. Three consecutive normal observations close an active alert. An
  explicit sync writes events to PostgreSQL after scoring. Bearing 4 produced
  nine warnings and one critical escalation in the recorded history.

## Fleet monitoring

| Bearing | Database ID | Zero-based X channel | Available indicators |
| --- | ---: | ---: | --- |
| 1 | 2 | 0 | Anomaly score, flag, and warning alerts |
| 2 | 3 | 2 | Anomaly score, flag, and warning alerts |
| 3 | 4 | 4 | Anomaly score, flag, and warning alerts |
| 4 | 1 | 6 | Full calibrated health pipeline, including critical alerts |

Bearings 1–3 have independent healthy-only models and warning-only alerts.
Their calibrated score, trend, and related outputs are unavailable. Raw anomaly
scores are relative to each bearing's own model. Live prediction serves Bearing 4.

## ML methodology

Each observation is summarized by RMS, standard deviation, peak, crest factor,
kurtosis, dominant frequency, and spectral energy. The scaler and Isolation
Forest fit the first 969 Bearing 4 observations, dated before midnight on
November 15, 2003 and treated as the healthy baseline. The 5th percentile of
those scores is the threshold (approximately −0.06108 for the serving run).

Bearing 4 maps raw scores to a clipped 0–100 health index using historical
reference scores. The trailing 45-minute median feeds the existing state
boundaries (NORMAL ≥ 53.42 and CRITICAL ≤ 4.99, shown rounded). The trend and
experimental RUL use historical windows. Feature deviations compare the current
observation with the healthy training baseline.

## Model benchmarking

All three detectors share the seven features, healthy-window scaler, and
5th-percentile calibration rule. Warning lead uses the first sustained raw
flag after the cutoff, with three consecutive readings and a 20-minute gap
limit. The reported latency comes from the original local batch pass and
excludes scaling and serialization.

| Detector | Warning lead | Assumed-healthy / total warnings | Post-cutoff flagged | Flag changes | Mean scoring time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Isolation Forest | 194.62 h | 4 / 23 | 65.46% | 135 | 0.00819 ms/row |
| One-Class SVM | 250.69 h | 1 / 27 | 76.16% | 185 | 0.00191 ms/row |
| Local Outlier Factor | 202.29 h | 0 / 29 | 73.29% | 171 | 0.00269 ms/row |

The first SVM warning lasted three readings. LOF recorded the fewest
assumed-healthy warning episodes. Isolation Forest had the fewest flag changes.
Run `python -m machineguard.benchmark.run --output-json benchmark-results.json`
to log a fresh comparison. Add `--no-mlflow` for offline use.

## Evaluation

| Bearing 4, smoothed history | Observed result |
| --- | --- |
| First sustained warning after the healthy cutoff | Nov 17, 2003 at 10:32:30 (205.12 h lead) |
| First sustained critical after the cutoff | Nov 19, 2003 at 11:16:07 (156.40 h lead) |
| Final recorded measurement | Nov 25, 2003 at 23:39:56 (0.95/100, CRITICAL) |
| Offline warning episodes | 23 total, 3 during the assumed-healthy window |
| Post-cutoff observations in DEGRADING or CRITICAL | 834 of 1,187 (70.26%) |
| Experimental RUL | 21 of 2,156 forecasts available (0.97%); 183.35 h mean absolute error to the recording endpoint |

The historical evaluator segments warning streaks when a reading fails the
warning criterion or a gap breaks the streak. Operational alert records use
recovery and escalation rules, so their counts describe different events.
Reproduce the two offline evaluations after preparing a local serving run.

```bash
python -m machineguard.evaluation
python -m machineguard.evaluation.rul_metrics
```

## Local setup

Start Docker and run these commands from the repository root with Python 3.14
installed (the version used in CI). [`.env.example`](.env.example) contains
local defaults. Host processes use the exported values and Compose uses its
service names within the Docker network.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
test -f .env || cp .env.example .env
set -a
. ./.env
set +a
touch mlflow.db
mkdir -p mlartifacts
docker compose up -d --wait postgres mlflow
```

MLflow is at [127.0.0.1:5001](http://127.0.0.1:5001) and PostgreSQL uses host
port 5433 by default. If the local `machineguard-isolation-forest-serving`
experiment has no finished run with the model, scaler, and threshold, log one
with `python -m machineguard.models.train`. Restart the API after changing the
serving run to clear its inference cache.

On a fresh PostgreSQL volume, Compose initializes the schema and alerts table.
For a volume created before the alerts migration, apply it once with
`docker compose exec -T postgres psql -v ON_ERROR_STOP=1 -U "$DB_USER" -d "$DB_NAME" < src/machineguard/database/alerts.sql`.

The committed feature CSV is sufficient to populate Bearing 4. To populate
all four bearings, extract the original Set 1 snapshots under
`data/raw/IMS/1st_test` and use the second preparation command. The importer
preserves existing scored Bearing 4 measurements and synchronizes alerts.

```bash
# Bearing 4 only, using the committed feature CSV
python -m machineguard.data.prepare_fleet --bearing-id 1

# Full fleet, using the downloaded Set 1 snapshots
python -m machineguard.data.prepare_fleet --raw-dir data/raw/IMS/1st_test

python -m uvicorn machineguard.api.main:app --host 127.0.0.1 --port 8000
```

Open a second terminal at the repository root and start the dashboard at
[127.0.0.1:8501](http://127.0.0.1:8501).

```bash
source .venv/bin/activate
set -a
. ./.env
set +a
python -m streamlit run src/machineguard/dashboard/app.py --server.address 127.0.0.1 --server.port 8501
```

To run the application containers instead of the two host processes, use
`docker compose up -d --build --wait api dashboard` once the local data and
model are ready.

## API

| Route | Purpose |
| --- | --- |
| `GET /health` | API process liveness |
| `GET /bearings` | Fleet status and calibration availability |
| `GET /measurements?bearing_id=1` | Ordered history, vibration features, and raw anomaly outputs |
| `GET /alerts?bearing_id=1` | Recent saved alert events |
| `POST /predict` | Score one set of Bearing 4 features |

[OpenAPI docs](http://127.0.0.1:8000/docs) show the payload schemas. Malformed
requests return 422 and unavailable dependencies return 503. Omit the
timestamp and bearing ID for a standalone prediction.

```bash
curl --fail-with-body http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"rms":0.063,"std":0.063,"peak":0.36,"crest_factor":5.7,"kurtosis":3.4,"dominant_frequency":45.0,"spectral_energy":100.0}'
```

## Testing and CI

```bash
ruff check .
MACHINEGUARD_TEST_DATABASE_URL=postgresql://machineguard:machineguard@127.0.0.1:5433/machineguard \
  python -m pytest
```

The PostgreSQL integration test uses temporary tables and skips when the test
URL is unset. GitHub Actions runs Ruff and pytest with PostgreSQL on pushes
and pull requests to `main`.

## Deployment

The repository retains its previously deployed AWS architecture (ECR, ECS,
RDS, and S3). The deployment workflow is manual-only while the AWS account
is unavailable. Local development and CI run independently of AWS.

## Limitations

Results describe one IMS recording and use an assumed healthy cutoff. Lead
times are measured to the final recorded measurement. The timing of physical
failure is unknown. Bearing 4's health index is relative to its calibration.
Experimental RUL projects the critical-score boundary and has low coverage
and poor historical accuracy. Maintenance recommendations are project-specific
decision support and have no industrial validation.

## License

MachineGuard source code is available under the [MIT License](LICENSE).
The original recordings and data derived from them are sourced from the NASA
IMS Bearings dataset and remain subject to its upstream terms. Review the
[NASA IMS Bearings catalog entry](https://data.nasa.gov/dataset/ims-bearings)
before redistributing data.

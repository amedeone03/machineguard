# Architecture

MachineGuard processes NASA IMS recordings into model scores, serves them through
an API, and applies shared analytics to fleet summaries and bearing histories.
[Back to MachineGuard](../README.md)

## Data and scoring

The [NASA IMS Bearings dataset](https://data.nasa.gov/dataset/ims-bearings)
contains recordings provided by the University of Cincinnati's Center for
Intelligent Maintenance Systems. MachineGuard uses one X-axis channel for each
of the four Set 1 bearings. Each of the 2,156 timestamped snapshots contains
20,480 samples per channel, approximately 44.2 million samples per bearing and
176.6 million across the four channels. The extracted dataset contains 8,624
feature rows.

Feature extraction summarizes each vibration signal with five time-domain and
two frequency-domain features. Each bearing uses a scaler and Isolation Forest
fitted to its own assumed-healthy window, with a threshold based on its
training scores. The prepared history contains features, raw anomaly scores,
and anomaly flags. See [fleet monitoring](fleet-monitoring.md) for channel
mapping and [health and evaluation](health-and-evaluation.md) for the Bearing 4
calibration.

## Components and responsibilities

| Component | Responsibility |
| --- | --- |
| PostgreSQL | Stores the bearing catalog, timestamped feature and anomaly measurements, and persistent alert episodes. |
| MLflow serving experiment | `machineguard-isolation-forest-serving` supplies the model, scaler, and threshold for Bearing 4. FastAPI caches the loaded pipeline. |
| MLflow benchmark experiment | `machineguard-anomaly-benchmark` stores candidate detector artifacts and metrics for offline comparison. |
| FastAPI | Reads fleet, history, and alerts from PostgreSQL. Computes the fleet summary with shared domain functions and runs Bearing 4 predictions from the serving model. |
| Streamlit | Renders fleet and bearing views. The detail view calls the shared Python analytics on history fetched from FastAPI. |
| Shared analytics | Derives Bearing 4 health, trend, experimental RUL, feature deviations, and recommendations. The alert detector is shared by alert sync and replay. |
| Alert sync | Reads scored history and reconciles persistent confirmations, escalations, and closures in PostgreSQL. |
| Docker and GitHub Actions | Compose runs services locally. GitHub Actions runs lint and tests, with a separate manual workflow for the prior AWS deployment. |

Replay renders the selected bearing through its current cursor. Its alerts
are derived from that visible history in memory. See
[alerts and replay](alerts-and-replay.md) and [deployment](deployment.md).

## API

| Route | Purpose |
| --- | --- |
| `GET /health` | API process liveness |
| `GET /bearings` | Fleet status and calibration availability |
| `GET /measurements?bearing_id=1` | Ordered history, vibration features, and raw anomaly outputs |
| `GET /alerts?bearing_id=1` | Recent saved alert events |
| `POST /predict` | Score one set of Bearing 4 features |

The local [OpenAPI docs](http://127.0.0.1:8000/docs) show the payload schemas.
Malformed requests return 422 and unavailable dependencies return 503. Omit
timestamp and bearing ID for standalone scoring. Supplying both updates the
matching stored measurement and returns 404 if it is missing.

```bash
curl --fail-with-body http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"rms":0.063,"std":0.063,"peak":0.36,"crest_factor":5.7,"kurtosis":3.4,"dominant_frequency":45.0,"spectral_energy":100.0}'
```

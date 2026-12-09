# MachineGuard

MachineGuard is a predictive-maintenance platform for vibration monitoring.
It turns NASA IMS Set 1 recordings into per-bearing anomaly signals and brings
health, alerts, and maintenance decision support into a Streamlit fleet dashboard.
The full stack runs locally without AWS.

![MachineGuard fleet monitoring dashboard](docs/machineguard-demo.gif)

> MachineGuard 2.0.0 fleet view with multi-bearing monitoring, calibrated Bearing 4 health, alerts, recommendations, and causal replay.

## Key results

- **Four real bearings and 8,624 feature observations.** The pipeline processed
  2,156 measurements per bearing and 176.6 million raw vibration samples across
  the four X-axis channels.
- **205.12 hours of sustained warning lead and 156.40 hours of sustained
  critical lead** on Bearing 4, measured to the final recorded measurement.
- **400 to 94 adjacent health-state changes** after trailing-median smoothing
  on Bearing 4.
- **Three anomaly detectors benchmarked.** Isolation Forest remains the serving model.

## Architecture

```mermaid
flowchart LR
    IMS["NASA IMS Set 1"] --> Features["Time and frequency features"]
    Features --> Models["Per-bearing Isolation Forests"]
    Models --> DB[("PostgreSQL measurements and alerts")]
    Models --> Serving["MLflow serving experiment"]
    Features --> Bench["Offline detector benchmark"]
    Bench --> BenchRuns["MLflow benchmark experiment"]
    DB --> API["FastAPI"]
    Serving --> API
    API --> UI["Streamlit fleet dashboard"]
    Domain["Shared health, trend, RUL and alert logic"] -.-> API
    Domain -.-> UI
    Domain -.-> Sync["Alert sync"]
    DB <--> Sync
```

[Architecture details and API routes](docs/architecture.md)

## Tech stack

- **ML and data** — Python, NumPy, pandas, SciPy, scikit-learn, MLflow
- **Backend** — FastAPI, PostgreSQL
- **Frontend** — Streamlit, Altair
- **Infrastructure** — Docker, GitHub Actions. The prior AWS deployment used
  ECS, ECR, RDS, and S3. [Deployment status](docs/deployment.md#aws-deployment)

## Core capabilities

- **Fleet monitoring** with per-bearing anomaly scores and warning alerts.
- **Calibrated Bearing 4 analytics** covering health state, degradation trend,
  feature explanations, and experimental remaining useful life (RUL).
- **Maintenance decision support** with recommendations and persistent alerts.
- **Causal replay and model benchmarking** for reviewing historical behavior.

## Documentation

| Guide | Covers |
| --- | --- |
| [Architecture](docs/architecture.md) | Data flow, storage, inference, and API routes |
| [Health and evaluation](docs/health-and-evaluation.md) | Calibration, state boundaries, trend, and historical warning metrics |
| [Model benchmarking](docs/model-benchmarking.md) | Isolation Forest, One-Class SVM, and Local Outlier Factor |
| [Alerts and replay](docs/alerts-and-replay.md) | Persistence, escalation, recovery, and causal playback |
| [Fleet monitoring](docs/fleet-monitoring.md) | Bearing IDs, channel mapping, calibration scope, and sorting |
| [Experimental RUL](docs/experimental-rul.md) | Forecast method, coverage, error, and limitations |
| [Deployment](docs/deployment.md) | Local setup, full-fleet import, CI, and prior AWS architecture |

<a name="local-setup"></a>

## Quick start

From the repository root with Python 3.14 and Docker running:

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

# Run training on a fresh MLflow store.
python -m machineguard.models.train
python -m machineguard.data.prepare_fleet --bearing-id 1
python -m uvicorn machineguard.api.main:app --host 127.0.0.1 --port 8000
```

In a second terminal at the repository root:

```bash
source .venv/bin/activate
MACHINEGUARD_API_URL=http://127.0.0.1:8000 \
  python -m streamlit run src/machineguard/dashboard/app.py --server.address 127.0.0.1 --server.port 8501
```

Open the [dashboard](http://127.0.0.1:8501) or [FastAPI docs](http://127.0.0.1:8000/docs).
See [deployment](docs/deployment.md#local-development) for full-fleet import,
existing databases, and running the application in Compose.

## Testing

```bash
ruff check .
python -m pytest
```

GitHub Actions runs lint and tests with PostgreSQL.
[Run the PostgreSQL integration test locally](docs/deployment.md#testing-and-ci).

## Limitations

- Lead times use the final recorded measurement of one IMS run. The exact
  physical failure time is unknown.
- Bearing 4's health scale is specific to its calibration. Bearings 1–3 have
  anomaly monitoring and warning alerts, with calibrated health unavailable.
- Experimental RUL has low coverage and poor historical accuracy. Maintenance
  recommendations are decision support without industrial validation.

## License

The source code uses the [MIT License](LICENSE). The recordings and data derived
from them are subject to the upstream terms of the [NASA IMS Bearings dataset](https://data.nasa.gov/dataset/ims-bearings).

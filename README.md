# MachineGuard

MachineGuard is a predictive-maintenance platform that turns NASA IMS Set 1
vibration recordings into per-bearing anomaly signals for fleet monitoring.
FastAPI, PostgreSQL, and MLflow support a Streamlit dashboard for health, alerts,
and maintenance recommendations. The full stack runs locally without AWS.

![Python](https://img.shields.io/badge/Python-34495e?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-34495e?style=flat-square&logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-34495e?style=flat-square&logo=fastapi&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-34495e?style=flat-square&logo=postgresql&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-34495e?style=flat-square&logo=mlflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-34495e?style=flat-square&logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-34495e?style=flat-square&logo=docker&logoColor=white)
![GitHub Actions CI](https://img.shields.io/github/actions/workflow/status/amedeone03/machineguard/tests.yml?branch=main&style=flat-square&label=CI&logo=githubactions&logoColor=white)
![MIT License](https://img.shields.io/badge/License-MIT-34495e?style=flat-square)

![MachineGuard fleet monitoring dashboard](docs/machineguard-demo.gif)

> MachineGuard 2.0.0 fleet view with calibrated Bearing 4 health, alerts, recommendations, and causal replay.

## Key results

| Metric | Result |
| --- | ---: |
| NASA IMS Set 1 bearings monitored | 4 |
| Feature observations | 8,624 (2,156 per bearing) |
| Raw vibration samples across four X-axis channels | 176.6 million |
| Bearing 4 sustained warning lead | 205.12 h |
| Bearing 4 sustained critical lead | 156.40 h |
| Bearing 4 adjacent health-state changes after trailing-median smoothing | 400 → 94 |
| Anomaly detectors benchmarked | 3 |

Lead times are measured to the final recorded measurement. Isolation Forest
remains the serving model.

## Architecture

Shared analytics power the API, fleet dashboard, and alert sync.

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
    Actions["GitHub Actions"] --> CI["Lint and tests"]
    Actions --> AWS["Manual AWS deployment"]
```

[Architecture details and API routes](docs/architecture.md)

## Tech stack

| Layer | Technologies |
| --- | --- |
| ML & data | Python · NumPy · pandas · SciPy · scikit-learn |
| Backend & storage | FastAPI · PostgreSQL · MLflow |
| Frontend | Streamlit · Altair |
| Infrastructure | Docker · GitHub Actions |
| Prior AWS deployment | ECS · ECR · RDS · S3 · [Deployment status](docs/deployment.md#aws-deployment) |

## Core capabilities

- **Fleet monitoring** with per-bearing anomaly scores and warning alerts.
- **Calibrated Bearing 4 health** with temporal smoothing, health states, and degradation trends.
- **Feature explanations** based on deviations from the healthy baseline.
- **Experimental remaining useful life (RUL)** estimates for Bearing 4.
- **Maintenance recommendations** and persistent operational alerts.
- **Causal replay** and offline model benchmarking with MLflow.

## Documentation

| Guide | Covers |
| --- | --- |
| [Architecture](docs/architecture.md) | Data flow, services, and API routes |
| [Health and evaluation](docs/health-and-evaluation.md) | Calibration, smoothing, trend, and historical metrics |
| [Model benchmarking](docs/model-benchmarking.md) | Isolation Forest, One-Class SVM, and Local Outlier Factor |
| [Alerts and replay](docs/alerts-and-replay.md) | Persistence, escalation, recovery, and causal playback |
| [Fleet monitoring](docs/fleet-monitoring.md) | Bearing and channel mapping, calibration scope, and sorting |
| [Experimental RUL](docs/experimental-rul.md) | Forecast method, coverage, error, and limitations |
| [Deployment](docs/deployment.md) | Local setup, full-fleet import, CI, and prior AWS architecture |

<a name="local-setup"></a>

## Quick start

Use Python 3.14 and run the commands from the repository root with Docker running.

**Install and start local services**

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

**Prepare Bearing 4 and start the API**

```bash
# Train only on a fresh MLflow store.
python -m machineguard.models.train
python -m machineguard.data.prepare_fleet --bearing-id 1
python -m uvicorn machineguard.api.main:app --host 127.0.0.1 --port 8000
```

**Start the dashboard in a second terminal**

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
MACHINEGUARD_TEST_DATABASE_URL=postgresql://machineguard:machineguard@127.0.0.1:5433/machineguard \
  python -m pytest
```

GitHub Actions runs linting and tests on pushes and pull requests.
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

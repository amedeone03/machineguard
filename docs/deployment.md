# Deployment and local development

Run the stack locally with Docker Compose and host processes, or run the API
and dashboard in Compose as well. This guide also documents CI and the prior
AWS deployment. [Back to MachineGuard](../README.md)

## Local development

Start with the [quick start](../README.md#quick-start) to install the project
under Python 3.14 and launch PostgreSQL and MLflow. The
[environment template](../.env.example) contains the host defaults. Host
processes use the exported values from `.env`. Compose services use internal
service names and ports.

| Service | Host address | Role |
| --- | --- | --- |
| PostgreSQL | `127.0.0.1:5433` by default | Measurements and persistent alerts |
| MLflow | [127.0.0.1:5001](http://127.0.0.1:5001) | Local tracking and artifacts |
| FastAPI | [127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) | Fleet, measurements, alerts, and Bearing 4 prediction |
| Streamlit | [127.0.0.1:8501](http://127.0.0.1:8501) | Fleet dashboard |

MLflow uses the local `mlflow.db` SQLite file and `mlartifacts/` directory.
Train with `python -m machineguard.models.train` when the
`machineguard-isolation-forest-serving` experiment lacks a finished run with
the model, scaler, and threshold. Restart FastAPI after changing the serving
run to clear its inference cache.

Compose initializes the schema and alerts table on a fresh PostgreSQL volume.
For older volumes that predate the alerts table, apply the
[alert migration](../src/machineguard/database/alerts.sql) once from the
repository root with the exported local settings:

```bash
docker compose exec -T postgres psql -v ON_ERROR_STOP=1 -U "$DB_USER" -d "$DB_NAME" \
  < src/machineguard/database/alerts.sql
```

## Prepare the fleet

The committed feature CSV is sufficient for Bearing 4. To import the full
fleet, download the Set 1 archive from the
[NASA IMS Bearings catalog](https://data.nasa.gov/dataset/ims-bearings) and
extract the timestamped snapshots under `data/raw/IMS/1st_test`. Run the
appropriate preparation command after setting up local PostgreSQL and a
serving run.

```bash
# Bearing 4 only, from the committed feature CSV
python -m machineguard.data.prepare_fleet --bearing-id 1

# All four bearings, with the original snapshots available
python -m machineguard.data.prepare_fleet --raw-dir data/raw/IMS/1st_test
```

Preparation preserves existing Bearing 4 history and synchronizes alerts.
Use the [quick start](../README.md#quick-start) for the host API and dashboard
commands. With the host processes stopped, run the application containers
after preparing the local model and data:

```bash
docker compose up -d --build --wait api dashboard
```

## Testing and CI

The [test workflow](../.github/workflows/tests.yml) runs Ruff and pytest with
a PostgreSQL service on pushes and pull requests to `main`.

```bash
ruff check .
MACHINEGUARD_TEST_DATABASE_URL=postgresql://machineguard:machineguard@127.0.0.1:5433/machineguard \
  python -m pytest
```

The PostgreSQL integration test uses temporary tables and skips when the test
URL is unset.

## AWS deployment

MachineGuard previously ran on AWS. The deployment is currently offline.
Local development and CI run independently of AWS.

| AWS component | Role in the prior deployment |
| --- | --- |
| Amazon ECR | Stored the Docker images. |
| Amazon ECS | Ran the FastAPI, Streamlit, and MLflow services. |
| Amazon RDS | Stored application data and MLflow metadata in PostgreSQL. |
| Amazon S3 | Stored MLflow model artifacts. |
| Application Load Balancer | Routed public requests to FastAPI or Streamlit. |

The retained [deploy workflow](../.github/workflows/deploy.yml) is manual-only
(`workflow_dispatch`). It uses GitHub Actions OIDC to assume an AWS role,
publish a commit-tagged ARM64 image to ECR, and update the API and dashboard
ECS services.

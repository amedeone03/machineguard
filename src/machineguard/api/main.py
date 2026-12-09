import logging
from datetime import datetime
from functools import lru_cache
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from mlflow.exceptions import MlflowException
from psycopg import OperationalError
from psycopg.errors import UndefinedTable
from psycopg.rows import dict_row
from pydantic import BaseModel, ConfigDict, Field

from machineguard import __version__
from machineguard.data.ingestion import (
    update_measurement_prediction,
)
from machineguard.database.alerts import list_recent_alerts
from machineguard.database.connection import get_connection
from machineguard.models.inference import (
    load_inference_pipeline,
    predict_anomaly,
)
from machineguard.services.fleet import BEARINGS, PRIMARY_BEARING, summarize_fleet

app = FastAPI(
    title="MachineGuard API",
    version=__version__,
)
logger = logging.getLogger(__name__)
BearingQuery = Annotated[int, Query(gt=0)]


@app.exception_handler(OperationalError)
async def database_unavailable(request: Request, exc: OperationalError):
    logger.warning("Database request failed for %s", request.url.path, exc_info=exc)
    return JSONResponse(status_code=503, content={"detail": "Database unavailable."})


@app.exception_handler(RequestValidationError)
async def invalid_request(_request: Request, exc: RequestValidationError):
    errors = [
        {key: value for key, value in error.items() if key not in {"input", "ctx"}}
        for error in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": jsonable_encoder(errors)})


class HealthResponse(BaseModel):
    status: Literal["ok"]
    service: Literal["machineguard"]


class MeasurementResponse(BaseModel):
    timestamp: datetime
    rms: float | None
    std: float | None
    peak: float | None
    crest_factor: float | None
    kurtosis: float | None
    dominant_frequency: float | None
    spectral_energy: float | None
    anomaly_score: float | None
    anomaly_flag: bool | None


class AlertResponse(BaseModel):
    bearing_name: str
    severity: Literal["WARNING", "CRITICAL"]
    started_at: datetime
    ended_at: datetime | None


class BearingResponse(BaseModel):
    id: int
    name: str
    experiment: str | None
    channel: str | None
    channel_index: int | None
    axis: str | None
    measurement_count: int
    latest_timestamp: datetime | None
    anomaly_score: float | None
    anomaly_flag: bool | None
    health_score: float | None
    health_state: Literal["NORMAL", "DEGRADING", "CRITICAL"] | None
    trend: Literal["STABLE", "DEGRADING", "RAPIDLY_DEGRADING"] | None
    active_alert_severity: Literal["WARNING", "CRITICAL"] | None
    recommendation: str | None


class PredictionRequest(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    bearing_id: Annotated[int, Field(gt=0)] | None = None
    timestamp: datetime | None = None

    rms: float = Field(ge=0)
    std: float = Field(ge=0)
    peak: float = Field(ge=0)
    crest_factor: float = Field(ge=0)
    kurtosis: float
    dominant_frequency: float = Field(ge=0)
    spectral_energy: float = Field(ge=0)


class PredictionResponse(BaseModel):
    anomaly_score: float
    anomaly_flag: bool
    status: Literal["NORMAL", "ANOMALOUS"]


@lru_cache
def get_inference_pipeline():
    try:
        return load_inference_pipeline()
    except (MlflowException, RuntimeError, OSError, StopIteration, KeyError) as exc:
        logger.warning("Unable to load the serving model", exc_info=exc)
        raise HTTPException(status_code=503, detail="Serving model unavailable.") from exc


@app.get("/health", response_model=HealthResponse)
def health():
    return {
        "status": "ok",
        "service": "machineguard",
    }


@app.get("/measurements", response_model=list[MeasurementResponse])
def get_measurements(bearing_id: BearingQuery = PRIMARY_BEARING.id):
    query = """
        SELECT
            timestamp,
            rms,
            std,
            peak,
            crest_factor,
            kurtosis,
            dominant_frequency,
            spectral_energy,
            anomaly_score,
            anomaly_flag
        FROM measurements
        WHERE bearing_id = %s
        ORDER BY timestamp;
    """

    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(query, (bearing_id,))

            columns = [
                description.name
                for description in cursor.description
            ]

            rows = cursor.fetchall()

    measurements = [
        dict(zip(columns, row, strict=True))
        for row in rows
    ]

    return measurements


@app.get("/alerts", response_model=list[AlertResponse])
def get_alerts(bearing_id: BearingQuery = PRIMARY_BEARING.id):
    try:
        return list_recent_alerts(bearing_id)
    except UndefinedTable as exc:
        raise HTTPException(status_code=503, detail="Apply the alerts database migration.") from exc


@app.get("/bearings", response_model=list[BearingResponse])
def get_bearings():
    with get_connection() as connection, connection.cursor(row_factory=dict_row) as cursor:
        cursor.execute("SELECT id, name, experiment, channel FROM bearings ORDER BY id")
        assets = cursor.fetchall()
        for asset in assets:
            configured = BEARINGS.get(asset["id"])
            asset["channel_index"] = configured.channel_index if configured else None
            asset["axis"] = configured.axis if configured else None
        cursor.execute(
            """SELECT bearing_id, timestamp, anomaly_score, anomaly_flag
               FROM measurements ORDER BY bearing_id, timestamp"""
        )
        measurements = cursor.fetchall()
        cursor.execute("SELECT to_regclass('alerts') IS NOT NULL AS ready")
        active_alerts = {}
        if cursor.fetchone()["ready"]:
            cursor.execute(
                """SELECT DISTINCT ON (bearing_id) bearing_id, severity FROM alerts
                   WHERE ended_at IS NULL
                   ORDER BY bearing_id, (severity = 'CRITICAL') DESC, started_at DESC"""
            )
            active_alerts = {row["bearing_id"]: row["severity"] for row in cursor.fetchall()}
    return summarize_fleet(assets, measurements, active_alerts)


@app.post(
    "/predict",
    response_model=PredictionResponse,
)
def predict(request: PredictionRequest):
    if request.bearing_id is not None and request.bearing_id != PRIMARY_BEARING.id:
        raise HTTPException(status_code=422, detail="Live prediction is available for Bearing 4 only.")

    features = {
        "rms": request.rms,
        "std": request.std,
        "peak": request.peak,
        "crest_factor": request.crest_factor,
        "kurtosis": request.kurtosis,
        "dominant_frequency": request.dominant_frequency,
        "spectral_energy": request.spectral_energy,
    }

    model, scaler, threshold = get_inference_pipeline()

    prediction = predict_anomaly(
        features=features,
        model=model,
        scaler=scaler,
        threshold=threshold,
    )

    if (
        request.bearing_id is not None
        and request.timestamp is not None
    ):
        updated_rows = update_measurement_prediction(
            bearing_id=request.bearing_id,
            timestamp=request.timestamp,
            anomaly_score=prediction["anomaly_score"],
            anomaly_flag=prediction["anomaly_flag"],
        )

        if updated_rows == 0:
            raise HTTPException(
                status_code=404,
                detail="Measurement not found.",
            )

    prediction["status"] = (
        "ANOMALOUS"
        if prediction["anomaly_flag"]
        else "NORMAL"
    )

    return prediction

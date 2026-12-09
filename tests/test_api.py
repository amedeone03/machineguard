from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from psycopg import OperationalError

from machineguard.api.main import app
from machineguard.models.train import ML_FEATURES

client = TestClient(app)


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "machineguard",
    }


def test_predict_healthy():
    payload = {
        "rms": 0.10902049,
        "std": 0.06008455,
        "peak": 0.413,
        "crest_factor": 3.7882787,
        "kurtosis": 3.7902499,
        "dominant_frequency": 986.328125,
        "spectral_energy": 757118.612018,
    }

    fake_prediction = {
        "anomaly_score": -0.014266786252688735,
        "anomaly_flag": False,
    }

    with patch(
        "machineguard.api.main.get_inference_pipeline",
        return_value=(object(), object(), -0.06108184766069839),
    ), patch(
        "machineguard.api.main.predict_anomaly",
        return_value=fake_prediction,
    ):
        response = client.post(
            "/predict",
            json=payload,
        )

    assert response.status_code == 200

    result = response.json()

    assert result["anomaly_flag"] is False
    assert result["status"] == "NORMAL"
    assert result["anomaly_score"] == -0.014266786252688735


def test_predict_rejects_negative_rms():
    payload = {
        "rms": -1,
        "std": 0.1,
        "peak": 1.0,
        "crest_factor": 2.0,
        "kurtosis": 3.0,
        "dominant_frequency": 1000,
        "spectral_energy": 100000,
    }

    response = client.post(
        "/predict",
        json=payload,
    )

    assert response.status_code == 422


def test_predict_returns_404_when_measurement_not_found():
    payload = {
        "bearing_id": 1,
        "timestamp": "2099-01-01T00:00:00",
        "rms": 0.10902049,
        "std": 0.06008455,
        "peak": 0.413,
        "crest_factor": 3.7882787,
        "kurtosis": 3.7902499,
        "dominant_frequency": 986.328125,
        "spectral_energy": 757118.612018,
    }

    fake_prediction = {
        "anomaly_score": -0.014266786252688735,
        "anomaly_flag": False,
    }

    with patch(
        "machineguard.api.main.get_inference_pipeline",
        return_value=(object(), object(), -0.06108184766069839),
    ), patch(
        "machineguard.api.main.predict_anomaly",
        return_value=fake_prediction,
    ), patch(
        "machineguard.api.main.update_measurement_prediction",
        return_value=0,
    ):
        response = client.post(
            "/predict",
            json=payload,
        )

    assert response.status_code == 404
    assert response.json() == {
        "detail": "Measurement not found."
    }


@pytest.mark.parametrize("route", ["measurements?bearing_id=0", "alerts?bearing_id=-1",
                                  "measurements?bearing_id=invalid"])
def test_invalid_bearing_query_does_not_open_database(route):
    with patch("machineguard.api.main.get_connection") as database:
        assert client.get(f"/{route}").status_code == 422
        database.assert_not_called()


def test_prediction_rejects_empty_payload_and_nonfinite_json():
    assert client.post("/predict", json={}).status_code == 422
    payload = '{"rms": NaN, "std": 1, "peak": 1, "crest_factor": 1, "kurtosis": 1, ' \
              '"dominant_frequency": 1, "spectral_energy": 1}'
    response = client.post("/predict", content=payload, headers={"Content-Type": "application/json"})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "rms"]


def test_dependency_failures_return_safe_service_unavailable_responses():
    with patch("machineguard.api.main.get_connection", side_effect=OperationalError("private detail")):
        response = client.get("/measurements")
        assert response.status_code == 503
        assert response.json() == {"detail": "Database unavailable."}
    with patch("machineguard.api.main.load_inference_pipeline", side_effect=RuntimeError("private detail")):
        response = client.post("/predict", json=dict.fromkeys(ML_FEATURES, 1))
        assert response.status_code == 503
        assert response.json() == {"detail": "Serving model unavailable."}

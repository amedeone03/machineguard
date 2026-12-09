import httpx

from machineguard.settings import dashboard_api_url

API_BASE_URL = dashboard_api_url()


def check_api_health():
    response = httpx.get(
        f"{API_BASE_URL}/health",
        timeout=10.0,
    )

    response.raise_for_status()

    return response.json()


def predict_anomaly(features):
    response = httpx.post(
        f"{API_BASE_URL}/predict",
        json=features,
        timeout=30.0,
    )

    response.raise_for_status()

    return response.json()

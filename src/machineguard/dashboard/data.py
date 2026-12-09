import httpx
import pandas as pd

from machineguard.dashboard.api_client import API_BASE_URL
from machineguard.services.fleet import PRIMARY_BEARING, add_health_indicators


def load_measurements(bearing_id=PRIMARY_BEARING.id):
    params = {} if bearing_id == PRIMARY_BEARING.id else {"bearing_id": bearing_id}
    response = httpx.get(f"{API_BASE_URL}/measurements", params=params, timeout=30.0)
    response.raise_for_status()
    return add_health_indicators(pd.DataFrame(response.json()), bearing_id)


def load_fleet():
    response = httpx.get(f"{API_BASE_URL}/bearings", timeout=30.0)
    response.raise_for_status()
    return response.json()
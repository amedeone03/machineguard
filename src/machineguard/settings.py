import os
from dataclasses import dataclass, field
from functools import lru_cache
from urllib.parse import urlsplit


@dataclass(frozen=True)
class DatabaseSettings:
    dbname: str
    user: str | None
    password: str | None = field(repr=False)
    host: str | None
    port: int


@lru_cache(maxsize=8)
def _database_settings(dbname, user, password, host, port):
    try:
        port = int(port)
        if not 1 <= port <= 65535:
            raise ValueError
    except ValueError:
        raise ValueError("DB_PORT must be an integer between 1 and 65535.") from None
    return DatabaseSettings(dbname, user, password, host, port)


def database_settings() -> DatabaseSettings:
    return _database_settings(
        os.getenv("DB_NAME", "machineguard"), os.getenv("DB_USER"), os.getenv("DB_PASSWORD"),
        os.getenv("DB_HOST"), os.getenv("DB_PORT", "5432"),
    )


def dashboard_api_url() -> str:
    value = os.getenv("MACHINEGUARD_API_URL", "http://127.0.0.1:8000").strip().rstrip("/")
    try:
        url = urlsplit(value)
        if url.scheme not in {"http", "https"} or not url.hostname or url.query or url.fragment:
            raise ValueError
        if url.port == 0:
            raise ValueError
    except ValueError:
        raise ValueError("MACHINEGUARD_API_URL must be an HTTP(S) base URL.") from None
    return value


def benchmark_tracking_uri() -> str:
    return os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5001")

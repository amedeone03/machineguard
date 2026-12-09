import pytest

from machineguard.settings import (
    benchmark_tracking_uri,
    dashboard_api_url,
    database_settings,
)


def test_local_defaults_and_environment_overrides(monkeypatch):
    for key in ("DB_HOST", "DB_PORT", "MACHINEGUARD_API_URL", "MLFLOW_TRACKING_URI"):
        monkeypatch.delenv(key, raising=False)
    assert database_settings().port == 5432
    assert dashboard_api_url() == "http://127.0.0.1:8000"
    assert benchmark_tracking_uri() == "http://127.0.0.1:5001"

    monkeypatch.setenv("DB_PORT", "5433")
    monkeypatch.setenv("DB_PASSWORD", "fixture-only-password")
    assert database_settings().port == 5433
    assert "fixture-only-password" not in repr(database_settings())
    assert database_settings() is database_settings()
    monkeypatch.setenv("MACHINEGUARD_API_URL", "https://example.test/api/")
    assert dashboard_api_url() == "https://example.test/api"


@pytest.mark.parametrize("port", ["bad", "0", "65536"])
def test_invalid_database_port_fails_with_setting_name(monkeypatch, port):
    monkeypatch.setenv("DB_PORT", port)
    with pytest.raises(ValueError, match="DB_PORT"):
        database_settings()


def test_invalid_dashboard_url_fails_with_setting_name(monkeypatch):
    monkeypatch.setenv("MACHINEGUARD_API_URL", "api:8000")
    with pytest.raises(ValueError, match="MACHINEGUARD_API_URL"):
        dashboard_api_url()

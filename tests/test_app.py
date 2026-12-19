import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from forecast_api.app import app
from forecast_api.cli import demo_request

client = TestClient(app)


def forecast_payload() -> dict:
    fixture = Path(__file__).resolve().parents[1] / "examples" / "forecast.json"
    return json.loads(fixture.read_text(encoding="utf-8"))


def test_health_and_forecast_fixture() -> None:
    assert client.get("/healthz").json() == {"status": "ok"}
    response = client.post("/v1/forecast", json=forecast_payload())
    assert response.status_code == 200
    assert response.json()["points"][0] == {"timestamp": "2026-01-05T00:00:00Z", "value": 9.0}


def test_backtest_demo_request_through_api() -> None:
    response = client.post("/v1/backtest", json=demo_request().model_dump(mode="json"))
    assert response.status_code == 200
    result = response.json()
    assert len(result["folds"]) == 3
    assert result["overall"]["seasonal_naive"]["predictions"] == 21


@pytest.mark.parametrize(
    "timestamp",
    ["2026-01-04T00:00:00", "2026-01-05T00:00:00Z", "2026-01-03T00:00:00Z", "1767484800"],
)
def test_rejects_invalid_naive_missing_or_duplicate_timestamps(timestamp: str) -> None:
    payload = forecast_payload()
    payload["history"][-1]["timestamp"] = timestamp
    assert client.post("/v1/forecast", json=payload).status_code == 422


def test_series_can_mix_offsets_when_intervals_are_regular_in_utc() -> None:
    payload = forecast_payload()
    payload["history"][-1]["timestamp"] = "2026-01-03T19:00:00-05:00"
    response = client.post("/v1/forecast", json=payload)
    assert response.status_code == 200
    assert response.json()["points"][0]["timestamp"] == "2026-01-05T00:00:00Z"


@pytest.mark.parametrize("horizon", [0, 91, "2", True])
def test_rejects_out_of_bounds_and_coerced_horizon(horizon: object) -> None:
    payload = forecast_payload()
    payload["horizon"] = horizon
    assert client.post("/v1/forecast", json=payload).status_code == 422


def test_nonfinite_input_returns_structured_validation_error() -> None:
    payload = forecast_payload()
    payload["history"][0]["value"] = float("nan")
    response = client.post(
        "/v1/forecast",
        content=json.dumps(payload),
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 422
    assert "input" not in response.json()["detail"][0]


def test_backtest_rejects_insufficient_history_for_fold_count() -> None:
    payload = demo_request().model_dump(mode="json")
    payload["folds"] = 10
    assert client.post("/v1/backtest", json=payload).status_code == 422


@pytest.mark.parametrize("period", [None, 5])
def test_seasonal_forecast_requires_sufficient_history_and_period(period: int | None) -> None:
    payload = forecast_payload()
    payload["season_period"] = period
    assert client.post("/v1/forecast", json=payload).status_code == 422


def test_naive_forecast_rejects_unused_season_period() -> None:
    payload = forecast_payload()
    payload["method"] = "naive"
    assert client.post("/v1/forecast", json=payload).status_code == 422


def test_forecast_can_cross_the_upper_history_year() -> None:
    payload = forecast_payload()
    for index, point in enumerate(payload["history"], start=28):
        point["timestamp"] = f"2199-12-{index}T00:00:00Z"
    response = client.post("/v1/forecast", json=payload)
    assert response.status_code == 200
    assert response.json()["points"][0]["timestamp"] == "2200-01-01T00:00:00Z"


def test_utc_overflow_returns_validation_error() -> None:
    payload = forecast_payload()
    payload["history"][0]["timestamp"] = "9999-12-31T23:59:00-05:00"
    assert client.post("/v1/forecast", json=payload).status_code == 422


def test_request_metadata_excludes_payload(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("INFO", logger="uvicorn.error.forecast")
    response = client.post(
        "/v1/forecast",
        json={"history": "synthetic payload to exclude"},
        headers={"x-request-id": "client-controlled"},
    )
    assert response.status_code == 422
    request_id = response.headers["x-request-id"]
    assert len(request_id) == 32
    assert request_id != "client-controlled"
    assert response.headers["cache-control"] == "no-store"
    assert f"request_id={request_id}" in caplog.text
    assert "route=/v1/forecast status=422" in caplog.text
    assert "synthetic payload" not in caplog.text

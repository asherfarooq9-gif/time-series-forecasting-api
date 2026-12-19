"""ASGI entry point for the time-series forecasting service."""

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from forecast_api.forecasting import backtest, forecast
from forecast_api.http import RequestLimits
from forecast_api.schema import (
    BacktestRequest,
    BacktestResponse,
    ForecastRequest,
    ForecastResponse,
)

app = FastAPI(
    title="Time Series Forecasting API",
    description="Forecast regular time series and compare benchmarks on rolling origins.",
    version="0.1.0",
)
app.add_middleware(RequestLimits)


@app.exception_handler(RequestValidationError)
async def invalid_request(_: Request, exc: RequestValidationError) -> JSONResponse:
    details = [{key: error[key] for key in ("loc", "type", "msg")} for error in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": details})


@app.get("/healthz")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/v1/forecast")
def forecast_series(request: ForecastRequest) -> ForecastResponse:
    return forecast(request)


@app.post("/v1/backtest")
def backtest_series(request: BacktestRequest) -> BacktestResponse:
    return backtest(request)

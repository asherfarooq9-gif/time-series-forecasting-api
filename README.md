# Time Series Forecasting API

Forecast a regular time series with a last-observation or seasonal-naive model. Compare both models on the same expanding rolling-origin folds through an API or deterministic offline demo. Everything runs locally with synthetic data and no model credentials.

## Run locally

Use Python 3.11 or later and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --locked
uv run --locked forecast-demo
uv run --locked uvicorn forecast_api.app:app
```

Open [the API docs](http://127.0.0.1:8000/docs) or run the example requests from a second terminal.

```bash
curl -fsS http://127.0.0.1:8000/healthz
curl -fsS http://127.0.0.1:8000/v1/forecast \
  -H 'Content-Type: application/json' --data-binary @examples/forecast.json
curl -fsS http://127.0.0.1:8000/v1/backtest \
  -H 'Content-Type: application/json' --data-binary @examples/backtest.json
```

## API

| Route | Inputs | Outputs |
| --- | --- | --- |
| `POST /v1/forecast` | `history`, `frequency`, `horizon`, `method`, `season_period` for the seasonal method | Future timestamp/value pairs |
| `POST /v1/backtest` | `history`, `frequency`, `horizon`, `season_period`, `folds`, optional `stride` | Both models' pooled, per-lead and per-fold scores plus dated actuals and predictions |

History contains 2–4,096 finite observations with timezone-aware timestamps at a regular hourly, daily or weekly UTC interval. History timestamps must fall within 1901–2199 after conversion to UTC. Forecast horizons are 1–90 steps. Seasonal periods are 2–365 steps. Invalid input returns HTTP 422. Backtesting defaults to three folds, with stride equal to the horizon. Supply a smaller stride to simulate more frequent forecast issuance. In that case pooled metrics count each origin/lead prediction individually, even when two forecasts predict the same timestamp.

## Forecasts and evaluation

- `naive` carries forward the latest available observed value.
- `seasonal_naive` repeats the latest complete cycle. Its period is configured by the caller.
- Folds use only observations at or before their origin for both models. Each score compares predictions with the subsequent, held-out observations. The response lists the origin and training size so this split can be inspected.
- MAE uses the series' units. RMSE penalizes larger residuals more. WAPE is the sum of absolute errors divided by the sum of absolute actuals. A zero denominator or an unrepresentable ratio returns JSON `null`.
- The bundled demo has a deterministic weekly cycle with a small upward drift. Its computed errors describe the fixture and are expected to favor the seasonal model. Compare on an independently held-out operational series before choosing a model.

The service supports one numeric series per request. It assumes regular absolute-time intervals, so local dates spanning daylight-saving transitions may require upstream resampling. It provides point estimates.

## Deployment behavior

Forecast and backtest requests enforce a 512 KiB body limit and a 10-second body-read deadline before JSON decoding. An oversized request returns HTTP 413 and a body that arrives too slowly returns HTTP 408. Size enforcement counts actual bytes, including requests submitted in chunks.

Forecast and backtest responses carry a server-generated `X-Request-ID` and `Cache-Control: no-store`. The Uvicorn application logger records the route, status, elapsed time and request ID without logging the input series. `GET /healthz` checks process liveness.

For networked deployment, terminate TLS and require authentication at a trusted reverse proxy. Apply ingress rate and connection limits there since the per-request body limit does not cap total concurrent memory. Configure Uvicorn’s concurrency limit for the worker’s memory and latency budget.

[Interview notes](docs/interview-notes.md)

## Local checks

```bash
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked bandit -r src -q
```

See the [local verification report](docs/verification.md) for the recorded checks.

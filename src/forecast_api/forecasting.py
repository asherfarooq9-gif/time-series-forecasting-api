"""Pure forecasting and model comparison functions."""

from collections.abc import Sequence
from math import fsum, isfinite, sqrt

from forecast_api.schema import (
    BacktestRequest,
    BacktestResponse,
    Fold,
    ForecastRequest,
    ForecastResponse,
    Method,
    Metrics,
    Point,
)

METHODS = (Method.NAIVE, Method.SEASONAL_NAIVE)
Observation = tuple[float, float]


def _predict(
    history: Sequence[float], horizon: int, method: Method, season_period: int
) -> list[float]:
    window = history[-season_period:] if method is Method.SEASONAL_NAIVE else history[-1:]
    return [window[offset % len(window)] for offset in range(horizon)]


def forecast(request: ForecastRequest) -> ForecastResponse:
    origin = request.history[-1].timestamp
    predictions = _predict(
        [point.value for point in request.history],
        request.horizon,
        request.method,
        request.season_period or 1,
    )
    return ForecastResponse(
        method=request.method,
        frequency=request.frequency,
        points=[
            Point(timestamp=origin + request.frequency.interval * lead, value=value)
            for lead, value in enumerate(predictions, start=1)
        ],
    )


def _metrics(observations: Sequence[Observation]) -> Metrics:
    residuals = [actual - prediction for actual, prediction in observations]
    absolute_error = fsum(map(abs, residuals))
    absolute_actual = fsum(abs(actual) for actual, _ in observations)
    count = len(observations)
    wape = absolute_error / absolute_actual if absolute_actual else None
    return Metrics(
        predictions=count,
        mae=absolute_error / count,
        rmse=sqrt(fsum(error**2 for error in residuals) / count),
        wape=wape if wape is not None and isfinite(wape) else None,
    )


def backtest(request: BacktestRequest) -> BacktestResponse:
    last_origin = len(request.history) - request.horizon
    first_origin = last_origin - (request.folds - 1) * request.fold_stride
    by_method_and_lead: dict[Method, list[list[Observation]]] = {
        method: [[] for _ in range(request.horizon)] for method in METHODS
    }

    values = [point.value for point in request.history]
    folds = []
    for train_end in range(first_origin, last_origin + 1, request.fold_stride):
        train = values[:train_end]
        actual = request.history[train_end : train_end + request.horizon]
        predictions = {}
        metrics = {}
        for method in METHODS:
            predicted = _predict(train, request.horizon, method, request.season_period)
            observations = list(zip((point.value for point in actual), predicted, strict=True))
            predictions[method] = predicted
            metrics[method] = _metrics(observations)
            for lead, observation in enumerate(observations):
                by_method_and_lead[method][lead].append(observation)
        folds.append(
            Fold(
                origin=request.history[train_end - 1].timestamp,
                train_points=train_end,
                actual=actual,
                predictions=predictions,
                metrics=metrics,
            )
        )

    return BacktestResponse(
        horizon=request.horizon,
        stride=request.fold_stride,
        season_period=request.season_period,
        overall={
            method: _metrics([row for rows in by_lead for row in rows])
            for method, by_lead in by_method_and_lead.items()
        },
        by_horizon={
            method: [_metrics(rows) for rows in by_lead]
            for method, by_lead in by_method_and_lead.items()
        },
        folds=folds,
    )

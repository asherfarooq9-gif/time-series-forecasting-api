from datetime import UTC, datetime, timedelta

import pytest

from forecast_api.cli import demo_request
from forecast_api.forecasting import backtest, forecast
from forecast_api.schema import BacktestRequest, ForecastRequest, Frequency, Method, Point


def points(values: list[float]) -> list[Point]:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    return [
        Point(timestamp=start + timedelta(days=index), value=value)
        for index, value in enumerate(values)
    ]


def test_naive_forecast_uses_last_value_and_advances_timestamps() -> None:
    request = ForecastRequest(frequency=Frequency.DAY, history=points([3, 7, 5]), horizon=3)
    result = forecast(request)
    assert result.method is Method.NAIVE
    assert [point.value for point in result.points] == [5, 5, 5]
    assert [point.timestamp.day for point in result.points] == [4, 5, 6]


def test_seasonal_forecast_repeats_cycle_beyond_one_period() -> None:
    request = ForecastRequest(
        frequency=Frequency.DAY,
        history=points([3, 7, 5, 9, 1]),
        horizon=5,
        method=Method.SEASONAL_NAIVE,
        season_period=3,
    )
    assert [point.value for point in forecast(request).points] == [5, 9, 1, 5, 9]


def test_backtest_reports_known_errors_with_chronological_folds() -> None:
    request = BacktestRequest(
        frequency=Frequency.DAY,
        history=points([2, 8, 3, 9, 4, 10]),
        horizon=2,
        season_period=2,
        folds=2,
    )
    result = backtest(request)
    assert [fold.train_points for fold in result.folds] == [2, 4]
    assert [fold.origin.day for fold in result.folds] == [2, 4]
    assert [fold.actual[0].timestamp.day for fold in result.folds] == [3, 5]
    assert result.overall[Method.SEASONAL_NAIVE].model_dump() == {
        "predictions": 4,
        "mae": 1.0,
        "rmse": 1.0,
        "wape": 4 / 26,
    }
    assert result.overall[Method.NAIVE].mae == 3
    assert result.overall[Method.NAIVE].rmse == pytest.approx(13**0.5)
    assert [score.mae for score in result.by_horizon[Method.NAIVE]] == [5, 1]


def test_first_fold_predictions_do_not_read_future_values() -> None:
    request = demo_request()
    original = backtest(request)
    changed = request.model_copy(deep=True)
    changed.history[original.folds[0].train_points].value += 50
    perturbed = backtest(changed)
    assert perturbed.folds[0].predictions == original.folds[0].predictions
    assert perturbed.folds[0].metrics != original.folds[0].metrics
    assert perturbed.folds[1].predictions != original.folds[1].predictions


def test_overlapping_validation_counts_each_origin_prediction() -> None:
    request = BacktestRequest(
        frequency=Frequency.DAY,
        history=points([2, 8, 3, 9, 4, 10]),
        horizon=3,
        season_period=2,
        folds=2,
        stride=1,
    )
    result = backtest(request)
    assert result.stride == 1
    assert result.overall[Method.NAIVE].predictions == 6
    assert result.folds[0].actual[1] == result.folds[1].actual[0]


@pytest.mark.parametrize("actual", [0.0, 5e-324])
def test_undefined_or_unrepresentable_wape_is_null(actual: float) -> None:
    request = BacktestRequest(
        frequency=Frequency.DAY,
        history=points([2, 8, actual, actual]),
        horizon=2,
        season_period=2,
        folds=1,
    )
    result = backtest(request)
    assert result.overall[Method.NAIVE].wape is None
    assert result.overall[Method.NAIVE].mae == 8


def test_demo_seasonal_improvement_is_computed_from_fixture() -> None:
    result = backtest(demo_request())
    assert result.overall[Method.SEASONAL_NAIVE].mae == 1
    assert result.overall[Method.NAIVE].mae > result.overall[Method.SEASONAL_NAIVE].mae

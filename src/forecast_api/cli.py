"""Run a package-contained offline backtest on deterministic synthetic demand."""

from datetime import UTC, datetime, timedelta

from forecast_api.forecasting import backtest
from forecast_api.schema import BacktestRequest, Frequency, Point


def demo_request() -> BacktestRequest:
    origin = datetime(2026, 1, 1, tzinfo=UTC)
    pattern = [42, 45, 46, 44, 50, 72, 65]
    observations = [
        Point(
            timestamp=origin + timedelta(days=day),
            value=pattern[day % len(pattern)] + day // 7,
        )
        for day in range(42)
    ]
    return BacktestRequest(
        frequency=Frequency.DAY,
        history=observations,
        horizon=7,
        season_period=7,
        folds=3,
    )


def main() -> None:
    result = backtest(demo_request())
    print(result.model_dump_json(indent=2))

"""Validate and document the forecast and backtest interfaces."""

from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Annotated, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator, model_validator

MAX_HISTORY = 4_096
MAX_HORIZON = 90
MAX_PERIOD = 365
MAX_FOLDS = 20
MAX_VALUE = 1_000_000_000_000


class Frequency(StrEnum):
    HOUR = "hourly"
    DAY = "daily"
    WEEK = "weekly"

    @property
    def interval(self) -> timedelta:
        return {
            Frequency.HOUR: timedelta(hours=1),
            Frequency.DAY: timedelta(days=1),
            Frequency.WEEK: timedelta(weeks=1),
        }[self]


class Method(StrEnum):
    NAIVE = "naive"
    SEASONAL_NAIVE = "seasonal_naive"


class RequestModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Point(RequestModel):
    timestamp: AwareDatetime
    value: Annotated[float, Field(strict=True, ge=-MAX_VALUE, le=MAX_VALUE, allow_inf_nan=False)]

    @field_validator("timestamp", mode="before")
    @classmethod
    def require_iso_datetime(cls, value: object) -> datetime:
        if isinstance(value, datetime):
            return value
        if isinstance(value, str):
            try:
                return datetime.fromisoformat(value)
            except ValueError:
                pass
        raise ValueError("timestamp must be an ISO 8601 date-time with a time zone")

    @field_validator("timestamp")
    @classmethod
    def normalize_timestamp(cls, value: datetime) -> datetime:
        try:
            return value.astimezone(UTC)
        except OverflowError as exc:
            raise ValueError("timestamp cannot be represented in UTC") from exc


class SeriesRequest(RequestModel):
    frequency: Frequency
    history: list[Point] = Field(min_length=2, max_length=MAX_HISTORY)
    horizon: Annotated[int, Field(strict=True, ge=1, le=MAX_HORIZON)]

    @model_validator(mode="after")
    def check_spacing(self) -> Self:
        if any(not 1901 <= point.timestamp.year <= 2199 for point in self.history):
            raise ValueError("history timestamp year must be within 1901–2199 in UTC")
        interval = self.frequency.interval
        for left, right in zip(self.history, self.history[1:], strict=False):
            if right.timestamp - left.timestamp != interval:
                raise ValueError(
                    "history must be ordered, unique and spaced at the requested frequency"
                )
        return self


class ForecastRequest(SeriesRequest):
    method: Method = Method.NAIVE
    season_period: Annotated[int, Field(strict=True, ge=2, le=MAX_PERIOD)] | None = None

    @model_validator(mode="after")
    def check_model_history(self) -> Self:
        if self.method is Method.NAIVE:
            if self.season_period is not None:
                raise ValueError("season_period is supported only by seasonal_naive")
        elif self.season_period is None or self.season_period > len(self.history):
            raise ValueError("seasonal_naive requires season_period observations")
        return self


class BacktestRequest(SeriesRequest):
    season_period: Annotated[int, Field(strict=True, ge=2, le=MAX_PERIOD)]
    folds: Annotated[int, Field(strict=True, ge=1, le=MAX_FOLDS)] = 3
    stride: Annotated[int, Field(strict=True, ge=1, le=MAX_HORIZON)] | None = None

    @property
    def fold_stride(self) -> int:
        return self.stride if self.stride is not None else self.horizon

    @model_validator(mode="after")
    def check_validation_history(self) -> Self:
        minimum = self.season_period + self.horizon + (self.folds - 1) * self.fold_stride
        if len(self.history) < minimum:
            raise ValueError(f"backtest requires at least {minimum} history points")
        return self


class ForecastResponse(BaseModel):
    method: Method
    frequency: Frequency
    points: list[Point]


class Metrics(BaseModel):
    predictions: int
    mae: float
    rmse: float
    wape: float | None


class Fold(BaseModel):
    origin: AwareDatetime
    train_points: int
    actual: list[Point]
    predictions: dict[Method, list[float]]
    metrics: dict[Method, Metrics]


class BacktestResponse(BaseModel):
    horizon: int
    stride: int
    season_period: int
    overall: dict[Method, Metrics]
    by_horizon: dict[Method, list[Metrics]]
    folds: list[Fold]

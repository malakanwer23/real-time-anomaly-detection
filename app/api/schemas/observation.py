"""Request and response models for observations and predictions."""

from datetime import UTC, datetime, timedelta
from typing import Annotated, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator, model_validator

from app.processing.schema import PHYSICAL_LIMITS, READING_COLUMNS, Status

MAX_BATCH_SIZE = 1000
MAX_CLOCK_SKEW = timedelta(minutes=5)

SENSOR_ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"


def _reading(name: str, unit: str):
    """Declare an optional reading limited to its physical range."""
    low, high = PHYSICAL_LIMITS[name]
    return Field(None, ge=low, le=high, allow_inf_nan=False, description=f"{name.capitalize()} in {unit}")


class ObservationIn(BaseModel):
    """One set of readings from one sensor. A lost reading may be null."""

    # Unknown fields are rejected, so a ground-truth label cannot slip in.
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "sensor_id": "LAB-TEST",
                    "timestamp": "2026-01-05T12:00:00Z",
                    "temperature": 44.1,
                    "pressure": 4.02,
                    "voltage": 226.9,
                    "current": 8.05,
                    "vibration": 1.79,
                    "status": "running",
                }
            ]
        },
    )

    sensor_id: Annotated[str, Field(pattern=SENSOR_ID_PATTERN)]
    timestamp: AwareDatetime = Field(description="ISO 8601 with a time zone")
    temperature: float | None = _reading("temperature", "°C")
    pressure: float | None = _reading("pressure", "bar")
    voltage: float | None = _reading("voltage", "V")
    current: float | None = _reading("current", "A")
    vibration: float | None = _reading("vibration", "mm/s")
    status: Status

    @field_validator("timestamp")
    @classmethod
    def normalize_timestamp(cls, value: datetime) -> datetime:
        """Convert to UTC and reject times in the future."""
        value = value.astimezone(UTC)
        if value > datetime.now(UTC) + MAX_CLOCK_SKEW:
            raise ValueError("timestamp lies in the future")
        return value

    @model_validator(mode="after")
    def require_a_reading(self) -> Self:
        """An observation without any reading carries no information."""
        if all(getattr(self, column) is None for column in READING_COLUMNS):
            raise ValueError("at least one reading is required")
        return self


class BatchIn(BaseModel):
    """Several observations scored in one request."""

    observations: list[ObservationIn] = Field(min_length=1, max_length=MAX_BATCH_SIZE)


class RecordOut(BaseModel):
    """A stored observation with its prediction."""

    observation_id: int
    sensor_id: str
    timestamp: datetime
    temperature: float | None
    pressure: float | None
    voltage: float | None
    current: float | None
    vibration: float | None
    status: Status
    is_anomaly: bool
    anomaly_score: float = Field(description="Higher is more unusual. Above 0 is an anomaly.")
    predicted_at: datetime
    model_version: str


class PredictionOut(RecordOut):
    """The answer to a prediction request."""

    duplicate: bool = Field(description="True if this observation was already stored")


class BatchOut(BaseModel):
    """Predictions in the order of the request."""

    count: int
    anomalies: int
    results: list[PredictionOut]


class RecordPage(BaseModel):
    """One page of stored records."""

    total: int = Field(description="Number of records matching the filters")
    items: list[RecordOut]


class SummaryOut(BaseModel):
    """Totals over everything stored."""

    total_observations: int
    total_anomalies: int
    latest_timestamp: datetime | None
    sensor_ids: list[str]

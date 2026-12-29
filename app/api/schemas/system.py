"""Request and response models for health and stream control."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class HealthOut(BaseModel):
    """`degraded` means the API runs but cannot score observations."""

    status: Literal["ok", "degraded"]
    database: bool
    model_version: str | None


class StreamStartIn(BaseModel):
    """Options for starting the simulation."""

    interval_seconds: float | None = Field(
        None, ge=0.1, le=60, description="Seconds between ticks. Uses the configured default if omitted."
    )


class StreamStatusOut(BaseModel):
    """State and counters of the simulator."""

    running: bool
    interval_seconds: float | None
    started_at: datetime | None
    observations_sent: int
    observations_dropped: int
    retries: int
    last_error: str | None

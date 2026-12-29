"""The telemetry schema shared by the simulator, the ML code and the API."""

from typing import Literal, get_args

Status = Literal["idle", "running", "high_load"]
STATUSES: tuple[str, ...] = get_args(Status)

READING_COLUMNS: list[str] = ["temperature", "pressure", "voltage", "current", "vibration"]
KEY_COLUMNS: list[str] = ["sensor_id", "timestamp"]
INPUT_COLUMNS: list[str] = [*KEY_COLUMNS, *READING_COLUMNS, "status"]

# Ground truth. These columns exist only in generated datasets and are used
# only by the evaluation code. The feature code never reads them.
LABEL_COLUMNS: list[str] = ["is_anomaly", "anomaly_type"]

UNITS: dict[str, str] = {
    "temperature": "°C",
    "pressure": "bar",
    "voltage": "V",
    "current": "A",
    "vibration": "mm/s",
}

# Widest values the instruments could report. A value outside these limits is a
# corrupt record, not an anomaly. The limits are deliberately far wider than the
# normal operating range, so real faults still reach the model.
PHYSICAL_LIMITS: dict[str, tuple[float, float]] = {
    "temperature": (-50.0, 250.0),
    "pressure": (0.0, 50.0),
    "voltage": (0.0, 500.0),
    "current": (0.0, 100.0),
    "vibration": (0.0, 100.0),
}

"""Validation and cleaning of raw telemetry tables."""

from dataclasses import asdict, dataclass

import pandas as pd

from app.processing.schema import INPUT_COLUMNS, KEY_COLUMNS, PHYSICAL_LIMITS, READING_COLUMNS, STATUSES


class DataValidationError(ValueError):
    """The table as a whole cannot be used (for example, a column is missing)."""


@dataclass(frozen=True)
class CleaningReport:
    """What cleaning did to a table."""

    rows_in: int
    rows_out: int
    duplicates_removed: int
    invalid_rows_removed: int
    invalid_values_blanked: int
    missing_values: int

    def to_dict(self) -> dict[str, int]:
        """Return the report as a JSON-friendly dictionary."""
        return asdict(self)


def clean_observations(raw: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Validate types and ranges, drop unusable rows and duplicates, sort by time.

    A row is dropped when its sensor ID, timestamp or status is unusable, or when
    it has no reading at all. A single bad reading is blanked to NaN instead, and
    the feature step imputes it. Extra columns, such as labels, pass through.
    """
    missing_columns = [column for column in INPUT_COLUMNS if column not in raw.columns]
    if missing_columns:
        raise DataValidationError(f"Missing required columns: {missing_columns}")

    frame = raw.copy()
    # Entries that cannot be parsed become NaT or NaN and are handled below.
    frame["timestamp"] = pd.to_datetime(
        frame["timestamp"], utc=True, errors="coerce", format="ISO8601"
    ).astype("datetime64[us, UTC]")

    blanked = 0
    for column in READING_COLUMNS:
        was_present = frame[column].notna()
        values = pd.to_numeric(frame[column], errors="coerce").astype(float)
        low, high = PHYSICAL_LIMITS[column]
        values = values.where(values.between(low, high))
        blanked += int((was_present & values.isna()).sum())
        frame[column] = values

    has_sensor = frame["sensor_id"].notna() & (frame["sensor_id"].astype(str).str.strip() != "")
    usable = (
        has_sensor
        & frame["timestamp"].notna()
        & frame["status"].isin(STATUSES)
        & frame[READING_COLUMNS].notna().any(axis=1)
    )
    invalid_rows = int((~usable).sum())
    frame = frame[usable]

    rows_before = len(frame)
    frame = frame.drop_duplicates(subset=KEY_COLUMNS, keep="first")
    duplicates = rows_before - len(frame)

    frame = frame.sort_values(["timestamp", "sensor_id"]).reset_index(drop=True)
    report = CleaningReport(
        rows_in=len(raw),
        rows_out=len(frame),
        duplicates_removed=duplicates,
        invalid_rows_removed=invalid_rows,
        invalid_values_blanked=blanked,
        missing_values=int(frame[READING_COLUMNS].isna().sum().sum()),
    )
    return frame, report

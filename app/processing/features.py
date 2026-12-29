"""Turns cleaned telemetry into the numeric features used by the models.

The same `transform` method runs during training, evaluation and live scoring.
Live scoring passes a sensor's recent history together with the new observation,
so the rolling features match those an offline run would have computed.
"""

import numpy as np
import pandas as pd

from app.processing.schema import READING_COLUMNS, STATUSES

DEVIATION_FEATURES = [f"{column}_dev" for column in READING_COLUMNS]
SUMMARY_FEATURES = ["max_abs_dev", "max_abs_sustained_dev", "min_log_change"]
FEATURE_COLUMNS = [*DEVIATION_FEATURES, *SUMMARY_FEATURES]

MIN_ROWS_PER_STATUS = 20
# Interquartile range of a normal distribution divided by its standard deviation.
IQR_TO_STD = 1.349
# Step-to-step change, in units of normal spread, assumed until enough rows exist.
NEUTRAL_CHANGE = 1.0
# Added before the logarithm so that an exactly frozen channel stays finite.
CHANGE_FLOOR = 0.01


class TelemetryPreprocessor:
    """Learns what is normal for each operating status, then builds features.

    The features of one observation are:

    - `<reading>_dev`: distance from the status median, in units of normal spread.
    - `max_abs_dev`: the largest of those distances, ignoring direction.
    - `max_abs_sustained_dev`: the same for the rolling median of each distance.
      A single spike barely moves a median; a drift does.
    - `min_log_change`: logarithm of the typical step-to-step change of the
      quietest channel. It drops sharply when a channel freezes.
    """

    def __init__(self, window: int = 12, max_fill_steps: int = 3) -> None:
        """Set the rolling window and the longest gap that forward fill may bridge."""
        if window < 2:
            raise ValueError("window must be at least 2")
        self.window = window
        self.max_fill_steps = max_fill_steps
        self.centers_: pd.DataFrame | None = None
        self.scales_: pd.DataFrame | None = None

    @property
    def history_length(self) -> int:
        """Earlier rows per sensor needed to reproduce the offline features.

        A window of `window` changes needs `window` earlier rows. The oldest of
        those may itself need filling from up to `max_fill_steps` rows before it.
        """
        return self.window + self.max_fill_steps

    def fit(self, frame: pd.DataFrame) -> "TelemetryPreprocessor":
        """Learn the median and spread of each reading per operating status.

        Call this with training rows only. Median and interquartile range are
        used because the training data may itself contain some anomalies.
        """
        counts = frame["status"].value_counts()
        too_few = [s for s in STATUSES if counts.get(s, 0) < MIN_ROWS_PER_STATUS]
        if too_few:
            raise ValueError(
                f"Need at least {MIN_ROWS_PER_STATUS} training rows per status; too few for {too_few}"
            )
        grouped = frame.groupby("status")[READING_COLUMNS]
        self.centers_ = grouped.median()
        spread = (grouped.quantile(0.75) - grouped.quantile(0.25)) / IQR_TO_STD
        self.scales_ = spread.clip(lower=1e-6)
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Return one feature row per input row, keeping the input's index.

        Only the current and earlier rows of the same sensor are used, so a
        feature never depends on the future.
        """
        if self.centers_ is None or self.scales_ is None:
            raise RuntimeError("TelemetryPreprocessor must be fitted before transform")
        if frame.empty:
            return pd.DataFrame(columns=FEATURE_COLUMNS, dtype=float)

        ordered = frame.sort_values(["sensor_id", "timestamp"])
        readings = self._impute(ordered)

        centers = self.centers_.loc[ordered["status"]].to_numpy()
        scales = self.scales_.loc[ordered["status"]].to_numpy()
        deviations = pd.DataFrame(
            (readings.to_numpy() - centers) / scales,
            index=ordered.index,
            columns=DEVIATION_FEATURES,
        )

        # `ordered` is sorted by sensor, and groupby().rolling() returns rows in
        # sensor order too, so the results line up by position.
        sensors = ordered["sensor_id"].to_numpy()
        sustained = deviations.groupby(sensors).rolling(self.window, min_periods=1).median()
        changes = deviations.groupby(sensors).diff().abs()
        typical_change = (
            changes.groupby(sensors)
            .rolling(self.window, min_periods=self.window // 2)
            .median()
            .fillna(NEUTRAL_CHANGE)
        )

        result = deviations.assign(
            max_abs_dev=deviations.abs().max(axis=1),
            max_abs_sustained_dev=sustained.abs().max(axis=1).to_numpy(),
            min_log_change=np.log(typical_change.min(axis=1).to_numpy() + CHANGE_FLOOR),
        )
        return result.loc[frame.index, FEATURE_COLUMNS]

    def _impute(self, ordered: pd.DataFrame) -> pd.DataFrame:
        """Fill gaps from the sensor's recent past, then from the status median."""
        filled = ordered.groupby("sensor_id")[READING_COLUMNS].ffill(limit=self.max_fill_steps)
        fallback = self.centers_.loc[ordered["status"]].set_axis(ordered.index)
        return filled.fillna(fallback)

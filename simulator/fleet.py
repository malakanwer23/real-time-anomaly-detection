"""A group of pump units and the offline dataset generated from it."""

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd

from simulator.faults import FaultInjector
from simulator.plant import SAMPLING_SECONDS, PumpUnit

DATASET_START = datetime(2026, 1, 5, tzinfo=UTC)


class PumpFleet:
    """Steps every unit together. Used by both the dataset and the live stream."""

    def __init__(self, sensor_count: int = 4, seed: int | None = 42) -> None:
        """Give each unit an independent random stream derived from one seed."""
        streams = np.random.SeedSequence(seed).spawn(sensor_count)
        generators = [np.random.default_rng(stream) for stream in streams]
        self.units = [PumpUnit(f"PUMP-{i:02d}", rng) for i, rng in enumerate(generators, start=1)]
        self.injectors = [FaultInjector(rng) for rng in generators]

    def step(self, timestamp: datetime) -> list[tuple[dict, str]]:
        """Return one (observation, ground-truth type) pair per unit."""
        return [
            injector.apply(unit.step(timestamp))
            for unit, injector in zip(self.units, self.injectors, strict=True)
        ]


def generate_dataset(
    steps: int = 5000,
    sensor_count: int = 4,
    seed: int = 42,
    missing_rate: float = 0.002,
    duplicate_rate: float = 0.002,
) -> pd.DataFrame:
    """Generate a labelled raw dataset, including gaps and repeated records.

    The same arguments always produce the same table.
    """
    fleet = PumpFleet(sensor_count, seed)
    rows = []
    for step in range(steps):
        timestamp = DATASET_START + timedelta(seconds=step * SAMPLING_SECONDS)
        for observation, anomaly_type in fleet.step(timestamp):
            rows.append(
                {**observation, "is_anomaly": int(anomaly_type != "normal"), "anomaly_type": anomaly_type}
            )
    frame = pd.DataFrame(rows)

    # Transmission problems: some readings get lost and some records arrive twice.
    rng = np.random.default_rng([seed, 1])
    for column in ["temperature", "pressure", "voltage", "current", "vibration"]:
        frame.loc[rng.random(len(frame)) < missing_rate, column] = np.nan
    repeated = frame[rng.random(len(frame)) < duplicate_rate]
    frame = pd.concat([frame, repeated]).sort_index(kind="stable").reset_index(drop=True)
    frame["timestamp"] = frame["timestamp"].map(lambda value: value.isoformat())
    return frame

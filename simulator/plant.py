"""Simulated laboratory cooling-pump units.

One call to `PumpUnit.step` advances a unit by one sampling step
(10 simulated seconds) and returns the readings its instruments would show.
"""

import math
from datetime import datetime

import numpy as np

SAMPLING_SECONDS = 10

# Probability of moving to another status at each step.
TRANSITIONS: dict[str, dict[str, float]] = {
    "idle": {"running": 0.010},
    "running": {"idle": 0.004, "high_load": 0.006},
    "high_load": {"running": 0.012},
}
CURRENT = {"idle": 0.5, "running": 8.0, "high_load": 13.0}  # A
PRESSURE = {"idle": 1.0, "running": 4.0, "high_load": 5.5}  # bar
VIBRATION = {"idle": 0.3, "running": 1.8, "high_load": 2.8}  # mm/s

SUPPLY_VOLTAGE = 230.0
LINE_RESISTANCE = 0.4  # ohm: voltage drop per ampere
HEATING_PER_AMPERE = 3.0  # °C above ambient at steady state
THERMAL_RESPONSE = 0.08  # share of the remaining temperature gap closed per step


class PumpUnit:
    """One pump with its own operating status, load and temperature."""

    def __init__(self, sensor_id: str, rng: np.random.Generator) -> None:
        """Create a unit in the running state at its steady temperature."""
        self.sensor_id = sensor_id
        self.rng = rng
        self.status = "running"
        self.load = 1.0
        self.temperature = 21.0 + HEATING_PER_AMPERE * CURRENT["running"]

    def step(self, timestamp: datetime) -> dict:
        """Advance by one sampling step and return a normal observation."""
        self._maybe_change_status()
        # Load wanders slowly around 1 (a mean-reverting random walk).
        self.load += 0.1 * (1.0 - self.load) + self.rng.normal(0, 0.01)

        current = CURRENT[self.status] * self.load
        self._update_temperature(current, timestamp)

        noise = self.rng.normal
        return {
            "sensor_id": self.sensor_id,
            "timestamp": timestamp,
            "temperature": round(self.temperature + noise(0, 0.4), 3),
            "pressure": round(max(0.0, PRESSURE[self.status] * self.load + noise(0, 0.06)), 3),
            "voltage": round(SUPPLY_VOLTAGE - LINE_RESISTANCE * current + noise(0, 1.2), 3),
            "current": round(max(0.0, current + noise(0, 0.12)), 3),
            "vibration": round(max(0.0, VIBRATION[self.status] * self.load + noise(0, 0.08)), 3),
            "status": self.status,
        }

    def _maybe_change_status(self) -> None:
        draw = self.rng.random()
        for target, probability in TRANSITIONS[self.status].items():
            if draw < probability:
                self.status = target
                return
            draw -= probability

    def _update_temperature(self, current: float, timestamp: datetime) -> None:
        """Move towards the steady temperature with a first-order lag."""
        hour = timestamp.hour + timestamp.minute / 60
        ambient = 21.0 + 1.5 * math.sin(2 * math.pi * (hour - 9) / 24)
        target = ambient + HEATING_PER_AMPERE * current
        self.temperature += THERMAL_RESPONSE * (target - self.temperature)

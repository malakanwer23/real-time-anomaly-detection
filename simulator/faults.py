"""Injects labelled faults into normal observations.

Point faults last one step, contextual faults a few steps, and collective faults
a few minutes. Labels are returned separately from the observation, so the live
stream can discard them and send only what a real sensor would report.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from simulator.plant import CURRENT, PRESSURE, VIBRATION

# Probability that a fault of each type starts at a given step.
START_PROBABILITY = {"point": 0.008, "contextual": 0.0015, "collective": 0.0006}
DURATION_STEPS = {"point": (1, 1), "contextual": (3, 8), "collective": (20, 40)}

FaultEffect = Callable[[dict, int], None]


@dataclass
class ActiveFault:
    """A fault in progress. `effect` changes an observation in place."""

    anomaly_type: str
    remaining: int
    effect: FaultEffect
    step: int = 0


class FaultInjector:
    """Decides when faults happen on one unit and applies them."""

    def __init__(self, rng: np.random.Generator) -> None:
        """Start without an active fault."""
        self.rng = rng
        self.active: ActiveFault | None = None

    def apply(self, observation: dict) -> tuple[dict, str]:
        """Return the possibly altered observation and its ground-truth type."""
        if self.active is None:
            self._maybe_start(observation)
        if self.active is None:
            return observation, "normal"

        fault = self.active
        altered = dict(observation)
        fault.effect(altered, fault.step)
        fault.step += 1
        fault.remaining -= 1
        if fault.remaining == 0:
            self.active = None
        return altered, fault.anomaly_type

    def _maybe_start(self, observation: dict) -> None:
        draw = self.rng.random()
        for anomaly_type, probability in START_PROBABILITY.items():
            if draw < probability:
                low, high = DURATION_STEPS[anomaly_type]
                builder = getattr(self, f"_{anomaly_type}_effect")
                self.active = ActiveFault(
                    anomaly_type, int(self.rng.integers(low, high + 1)), builder(observation)
                )
                return
            draw -= probability

    def _point_effect(self, _: dict) -> FaultEffect:
        """One reading jumps, as with a power glitch or an electrical spike."""
        channel = str(self.rng.choice(["temperature", "pressure", "voltage", "current", "vibration"]))
        low, high = {
            "temperature": (10, 30),
            "pressure": (1.0, 3.0),
            "voltage": (10, 35),
            "current": (2.0, 6.0),
            "vibration": (1.0, 5.0),
        }[channel]
        size = self.rng.uniform(low, high)
        if channel == "voltage" and self.rng.random() < 0.5:
            size = -size  # voltage can sag as well as spike

        def effect(observation: dict, _step: int) -> None:
            observation[channel] = round(observation[channel] + size, 3)

        return effect

    def _contextual_effect(self, observation: dict) -> FaultEffect:
        """Readings are ordinary in general but wrong for the reported status."""
        if observation["status"] == "idle":
            # The pump reports idle while its motor is still drawing power.
            def effect(obs: dict, _step: int) -> None:
                obs["current"] = round(obs["current"] + CURRENT["running"] - CURRENT["idle"], 3)
                obs["vibration"] = round(obs["vibration"] + VIBRATION["running"] - VIBRATION["idle"], 3)
        else:
            # The pump runs, but pressure is at the idle level (loss of prime).
            def effect(obs: dict, _step: int) -> None:
                obs["pressure"] = round(obs["pressure"] / PRESSURE[obs["status"]] * PRESSURE["idle"], 3)

        return effect

    def _collective_effect(self, observation: dict) -> FaultEffect:
        """A sequence is abnormal although its single readings can look normal."""
        if self.rng.random() < 0.5:
            # Bearing wear: vibration and temperature creep upwards together.
            slope = self.rng.uniform(0.02, 0.05)

            def drift(obs: dict, step: int) -> None:
                obs["vibration"] = round(obs["vibration"] + slope * (step + 1), 3)
                obs["temperature"] = round(obs["temperature"] + 6 * slope * (step + 1), 3)

            return drift

        # Frozen instrument: one channel repeats its last plausible value.
        channel = str(self.rng.choice(["temperature", "pressure", "vibration"]))
        frozen_value = observation[channel]

        def freeze(obs: dict, _step: int) -> None:
            obs[channel] = frozen_value

        return freeze

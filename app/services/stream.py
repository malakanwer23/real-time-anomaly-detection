"""Starts and stops the simulator that runs next to the API."""

import threading
from collections.abc import Callable

from app.core.errors import StreamStateError
from simulator.stream_generator import StreamSimulator


class StreamService:
    """Owns at most one running simulator."""

    def __init__(self, simulator_factory: Callable[[], StreamSimulator]) -> None:
        """Keep the factory. The simulator is created on first start."""
        self._factory = simulator_factory
        self._simulator: StreamSimulator | None = None
        self._lock = threading.Lock()

    def start(self, interval_seconds: float) -> dict:
        """Start streaming, or resume with the state from before the last stop."""
        with self._lock:
            if self._simulator is None:
                self._simulator = self._factory()
            if self._simulator.is_running:
                raise StreamStateError("The simulation is already running")
            self._simulator.start(interval_seconds)
            return self._simulator.status()

    def stop(self) -> dict:
        """Stop streaming."""
        with self._lock:
            if self._simulator is None or not self._simulator.is_running:
                raise StreamStateError("The simulation is not running")
            self._simulator.stop()
            return self._simulator.status()

    def status(self) -> dict:
        """Return the simulator's counters, or zeros if it never ran."""
        if self._simulator is None:
            return StreamSimulator.empty_status()
        return self._simulator.status()

    def shutdown(self) -> None:
        """Stop a running simulator when the application exits."""
        with self._lock:
            if self._simulator is not None:
                self._simulator.stop()

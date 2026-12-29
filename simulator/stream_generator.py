"""Streams simulated observations to the backend over HTTP.

The API starts this in a background thread. It also runs on its own:

    python -m simulator.stream_generator --interval 1
"""

import argparse
import logging
import threading
import time
from datetime import UTC, datetime

import httpx

from app.core.config import get_settings
from simulator.fleet import PumpFleet

logger = logging.getLogger(__name__)

BATCH_ENDPOINT = "/api/predict/batch"


class StreamSimulator:
    """Generates one observation per unit at each tick and posts them as a batch."""

    def __init__(
        self,
        fleet: PumpFleet,
        client: httpx.Client,
        max_attempts: int = 5,
        backoff_seconds: float = 0.5,
        max_backoff_seconds: float = 8.0,
    ) -> None:
        """Set up without starting. `client` needs the backend as its base URL."""
        self.fleet = fleet
        self.client = client
        self.max_attempts = max_attempts
        self.backoff_seconds = backoff_seconds
        self.max_backoff_seconds = max_backoff_seconds
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._status = self.empty_status()

    @staticmethod
    def empty_status() -> dict:
        """Status of a simulator that has never run."""
        return {
            "running": False,
            "interval_seconds": None,
            "started_at": None,
            "observations_sent": 0,
            "observations_dropped": 0,
            "retries": 0,
            "last_error": None,
        }

    @property
    def is_running(self) -> bool:
        """Whether the background thread is alive."""
        return self._thread is not None and self._thread.is_alive()

    def status(self) -> dict:
        """Return a copy of the counters."""
        return {**self._status, "running": self.is_running}

    def start(self, interval_seconds: float) -> None:
        """Start the background thread. The units continue from their last state."""
        if self.is_running:
            raise RuntimeError("Simulator is already running")
        self._stop_event.clear()
        self._status.update(interval_seconds=interval_seconds, started_at=datetime.now(UTC), last_error=None)
        self._thread = threading.Thread(
            target=self._run, args=(interval_seconds,), name="stream-simulator", daemon=True
        )
        self._thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        """Ask the thread to finish and wait for it."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout)

    def _run(self, interval_seconds: float) -> None:
        while not self._stop_event.is_set():
            began = time.monotonic()
            self.send(self.next_batch())
            # Subtract the time spent sending, so the rate stays close to the target.
            self._stop_event.wait(max(0.0, interval_seconds - (time.monotonic() - began)))

    def next_batch(self) -> list[dict]:
        """Advance every unit once and return JSON-ready observations.

        The ground-truth label is discarded here. The backend never receives it.
        """
        now = datetime.now(UTC)
        return [{**observation, "timestamp": now.isoformat()} for observation, _label in self.fleet.step(now)]

    def send(self, batch: list[dict]) -> bool:
        """Post a batch, retrying temporary failures. Return whether it arrived.

        Connection errors and 5xx responses are retried with growing pauses.
        Other error codes mean the request itself is wrong, so it is dropped.
        Resending is safe because the backend recognizes duplicates.
        """
        for attempt in range(1, self.max_attempts + 1):
            try:
                response = self.client.post(BATCH_ENDPOINT, json={"observations": batch})
                response.raise_for_status()
            except httpx.HTTPStatusError as error:
                self._status["last_error"] = f"HTTP {error.response.status_code}"
                if error.response.status_code < 500:
                    break
            except httpx.TransportError as error:
                self._status["last_error"] = f"{type(error).__name__}: {error}"
            else:
                self._status["observations_sent"] += len(batch)
                self._status["last_error"] = None
                return True

            if attempt < self.max_attempts:
                self._status["retries"] += 1
                pause = min(self.backoff_seconds * 2 ** (attempt - 1), self.max_backoff_seconds)
                logger.warning("Send failed (%s). Retrying in %.1f s", self._status["last_error"], pause)
                if self._stop_event.wait(pause):
                    break
        self._status["observations_dropped"] += len(batch)
        logger.error("Dropped %d observations: %s", len(batch), self._status["last_error"])
        return False


def create_simulator(backend_url: str, sensor_count: int) -> StreamSimulator:
    """Build a simulator with a fresh random seed, so every run differs."""
    client = httpx.Client(base_url=backend_url, timeout=5.0, trust_env=False)
    return StreamSimulator(PumpFleet(sensor_count, seed=None), client)


def main() -> None:
    """Stream from the command line until Ctrl+C."""
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Stream simulated observations to the backend")
    parser.add_argument("--url", default=settings.stream_backend_url)
    parser.add_argument("--interval", type=float, default=settings.stream_default_interval_seconds)
    parser.add_argument("--sensors", type=int, default=settings.stream_sensor_count)
    args = parser.parse_args()

    logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    simulator = create_simulator(args.url, args.sensors)
    simulator.start(args.interval)
    print(f"Streaming to {args.url} every {args.interval} s. Press Ctrl+C to stop.")
    try:
        while simulator.is_running:
            time.sleep(5)
            status = simulator.status()
            print(f"sent={status['observations_sent']} dropped={status['observations_dropped']}")
    except KeyboardInterrupt:
        simulator.stop()
        print(f"Stopped. {simulator.status()}")


if __name__ == "__main__":
    main()

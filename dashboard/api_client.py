"""HTTP client for the backend. The dashboard gets all its data through it."""

from datetime import datetime

import httpx


class BackendError(Exception):
    """The backend could not be reached or refused the request."""


class BackendClient:
    """One method per endpoint used by the dashboard."""

    def __init__(self, client: httpx.Client) -> None:
        """Wrap an HTTP client whose base URL is the backend."""
        self._client = client

    @classmethod
    def connect(cls, base_url: str) -> "BackendClient":
        """Create a client for the given backend URL."""
        return cls(httpx.Client(base_url=base_url, timeout=10.0, trust_env=False))

    def _request(self, method: str, path: str, **options) -> dict:
        try:
            response = self._client.request(method, path, **options)
        except httpx.TransportError as error:
            raise BackendError(f"Backend not reachable ({type(error).__name__})") from error
        if response.is_error:
            try:
                detail = response.json()["detail"]
            except (ValueError, KeyError, TypeError):
                detail = response.reason_phrase
            raise BackendError(f"{detail} (HTTP {response.status_code})")
        return response.json()

    def summary(self) -> dict:
        """Totals over all stored records."""
        return self._request("GET", "/api/summary")

    def metrics(self) -> dict:
        """The offline evaluation report."""
        return self._request("GET", "/api/metrics")

    def observations(
        self,
        sensor_id: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int = 100,
    ) -> dict:
        """Stored observations, newest first."""
        return self._request("GET", "/api/observations", params=_filters(sensor_id, start, end, limit))

    def anomalies(
        self,
        sensor_id: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int = 1000,
    ) -> dict:
        """Detected anomalies, newest first."""
        return self._request("GET", "/api/anomalies", params=_filters(sensor_id, start, end, limit))

    def stream_status(self) -> dict:
        """State and counters of the simulator."""
        return self._request("GET", "/api/stream/status")

    def start_stream(self, interval_seconds: float) -> dict:
        """Start the simulation."""
        return self._request("POST", "/api/stream/start", json={"interval_seconds": interval_seconds})

    def stop_stream(self) -> dict:
        """Stop the simulation."""
        return self._request("POST", "/api/stream/stop")


def _filters(sensor_id: str | None, start: datetime | None, end: datetime | None, limit: int) -> dict:
    candidates = {
        "sensor_id": sensor_id,
        "start": start.isoformat() if start else None,
        "end": end.isoformat() if end else None,
        "limit": limit,
    }
    return {name: value for name, value in candidates.items() if value is not None}

import json
import threading
import time

import httpx
import pytest

from app.api.schemas.observation import BatchIn
from app.core.errors import StreamStateError
from app.services.stream import StreamService
from simulator.fleet import PumpFleet
from simulator.stream_generator import StreamSimulator


def build_simulator(handler, **options) -> StreamSimulator:
    """Create a simulator whose HTTP calls go to `handler` instead of a server."""
    client = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://test")
    return StreamSimulator(PumpFleet(2, seed=1), client, **{"backoff_seconds": 0.001, **options})


def accept(_request):
    return httpx.Response(200, json={})


def wait_until(condition, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "condition not reached in time"
        time.sleep(0.005)


def test_batch_matches_the_api_schema_and_has_no_labels():
    batch = build_simulator(accept).next_batch()
    BatchIn(observations=batch)  # raises if a field is missing or unexpected
    assert {item["sensor_id"] for item in batch} == {"PUMP-01", "PUMP-02"}
    assert not {"is_anomaly", "anomaly_type"} & set(batch[0])


def test_observations_are_sent_in_chronological_order():
    received = []

    def handler(request):
        received.extend(json.loads(request.content)["observations"])
        return accept(request)

    simulator = build_simulator(handler)
    simulator.start(0.001)
    wait_until(lambda: len(received) >= 10)
    simulator.stop()
    times = [item["timestamp"] for item in received]
    assert times == sorted(times)


def test_simulator_can_stop_and_restart():
    simulator = build_simulator(accept)
    simulator.start(0.001)
    wait_until(lambda: simulator.status()["observations_sent"] > 0)
    simulator.stop()
    assert not simulator.is_running
    sent = simulator.status()["observations_sent"]
    simulator.start(0.001)
    wait_until(lambda: simulator.status()["observations_sent"] > sent)
    simulator.stop()


def test_connection_failure_is_retried_with_the_same_batch():
    bodies = []

    def handler(request):
        bodies.append(request.content)
        if len(bodies) < 3:
            raise httpx.ConnectError("refused", request=request)
        return accept(request)

    simulator = build_simulator(handler)
    assert simulator.send(simulator.next_batch()) is True
    assert len(bodies) == 3
    assert len(set(bodies)) == 1
    assert simulator.status()["retries"] == 2
    assert simulator.status()["last_error"] is None


def test_server_error_is_dropped_after_the_last_attempt():
    simulator = build_simulator(lambda _request: httpx.Response(503), max_attempts=3)
    assert simulator.send(simulator.next_batch()) is False
    status = simulator.status()
    assert (status["retries"], status["observations_dropped"]) == (2, 2)
    assert status["last_error"] == "HTTP 503"


def test_rejected_request_is_not_retried():
    simulator = build_simulator(lambda _request: httpx.Response(422))
    assert simulator.send(simulator.next_batch()) is False
    assert simulator.status()["retries"] == 0


def test_stop_interrupts_a_long_retry_pause():
    failed = threading.Event()

    def handler(request):
        failed.set()
        raise httpx.ConnectError("refused", request=request)

    simulator = build_simulator(handler, backoff_seconds=60, max_backoff_seconds=60)
    simulator.start(1)
    assert failed.wait(5)
    began = time.monotonic()
    simulator.stop()
    assert time.monotonic() - began < 5
    assert not simulator.is_running


def test_service_rejects_a_second_start_and_an_idle_stop():
    service = StreamService(lambda: build_simulator(accept))
    with pytest.raises(StreamStateError):
        service.stop()
    service.start(0.01)
    with pytest.raises(StreamStateError):
        service.start(0.01)
    assert service.stop()["running"] is False

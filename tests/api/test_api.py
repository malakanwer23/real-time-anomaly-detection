from datetime import UTC, datetime, timedelta

import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from simulator.fleet import PumpFleet
from simulator.stream_generator import StreamSimulator


def test_health_reports_the_loaded_model(client, detector):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "database": True, "model_version": detector.version}


def test_predict_returns_a_stored_prediction(client, make_payload):
    response = client.post("/api/predict", json=make_payload())
    body = response.json()
    assert response.status_code == 200
    assert body["is_anomaly"] is False
    assert body["anomaly_score"] <= 0
    assert body["duplicate"] is False
    assert client.get("/api/observations").json()["items"][0]["observation_id"] == body["observation_id"]


def test_predict_flags_a_contextual_anomaly(client, make_payload):
    body = client.post("/api/predict", json=make_payload(status="idle")).json()
    assert body["is_anomaly"] is True
    assert body["anomaly_score"] > 0


def test_predict_accepts_a_missing_reading(client, make_payload):
    response = client.post("/api/predict", json=make_payload(voltage=None))
    assert response.status_code == 200
    assert response.json()["voltage"] is None


def test_batch_counts_anomalies_and_keeps_order(client, make_payload):
    batch = [make_payload(0), make_payload(1, status="idle"), make_payload(2)]
    body = client.post("/api/predict/batch", json={"observations": batch}).json()
    assert body["count"] == 3
    assert body["results"][1]["is_anomaly"] is True
    assert body["anomalies"] == sum(result["is_anomaly"] for result in body["results"])


@pytest.mark.parametrize(
    "changes",
    [
        {"temperature": "hot"},
        {"pressure": -3},
        {"voltage": 100000},
        {"status": "exploded"},
        {"sensor_id": ""},
        {"sensor_id": "x; DROP TABLE observations"},
        {"timestamp": "yesterday"},
        {"timestamp": "2026-01-05T12:00:00"},
        {"is_anomaly": 1},
        dict.fromkeys(["temperature", "pressure", "voltage", "current", "vibration"]),
    ],
    ids=lambda changes: ",".join(changes),
)
def test_invalid_observation_is_rejected(client, make_payload, changes):
    response = client.post("/api/predict", json=make_payload(**changes))
    assert response.status_code == 422
    assert client.get("/api/summary").json()["total_observations"] == 0


def test_future_timestamp_is_rejected(client, make_payload):
    future = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
    assert client.post("/api/predict", json=make_payload(timestamp=future)).status_code == 422


def test_one_invalid_item_rejects_the_whole_batch(client, make_payload):
    batch = [make_payload(0), make_payload(1, status="exploded")]
    assert client.post("/api/predict/batch", json={"observations": batch}).status_code == 422
    assert client.get("/api/summary").json()["total_observations"] == 0


def test_empty_batch_is_rejected(client):
    assert client.post("/api/predict/batch", json={"observations": []}).status_code == 422


def test_anomalies_can_be_filtered(client, make_payload):
    batch = [
        make_payload(0),
        make_payload(1, status="idle"),
        make_payload(1, status="idle", sensor_id="PUMP-02"),
    ]
    client.post("/api/predict/batch", json={"observations": batch})
    everything = client.get("/api/anomalies").json()
    one_sensor = client.get("/api/anomalies", params={"sensor_id": "PUMP-02"}).json()
    later = client.get("/api/anomalies", params={"start": "2026-01-05T12:00:11Z"}).json()
    high = client.get("/api/anomalies", params={"min_score": 0.99}).json()
    assert everything["total"] == 2
    assert all(item["is_anomaly"] for item in everything["items"])
    assert [item["sensor_id"] for item in one_sensor["items"]] == ["PUMP-02"]
    assert later["total"] == high["total"] == 0


@pytest.mark.parametrize(
    "params",
    [
        {"limit": 0},
        {"limit": 100000},
        {"offset": -1},
        {"start": "not-a-date"},
        {"start": "2026-01-06T00:00:00Z", "end": "2026-01-05T00:00:00Z"},
    ],
)
def test_invalid_query_is_rejected(client, params):
    assert client.get("/api/observations", params=params).status_code == 422


def test_missing_model_degrades_health_and_blocks_predictions(api_settings, tmp_path, make_payload):
    settings = api_settings.model_copy(update={"artifacts_dir": tmp_path / "empty"})
    with TestClient(create_app(settings)) as client:
        assert client.get("/health").json()["status"] == "degraded"
        response = client.post("/api/predict", json=make_payload())
        assert response.status_code == 503
        assert "bootstrap" in response.json()["detail"]
        assert client.get("/api/observations").status_code == 200


def test_metrics_returns_the_report(client, api_settings):
    api_settings.evaluation_report_path.write_text('{"algorithms": {}}', encoding="utf-8")
    try:
        assert client.get("/api/metrics").json() == {"algorithms": {}}
    finally:
        api_settings.evaluation_report_path.unlink()


def test_metrics_without_a_report_returns_503(client):
    assert client.get("/api/metrics").status_code == 503


def test_stream_can_be_started_and_stopped(client, monkeypatch):
    transport = httpx.MockTransport(lambda _request: httpx.Response(200, json={}))
    simulator = StreamSimulator(
        PumpFleet(1, seed=1), httpx.Client(transport=transport, base_url="http://test")
    )
    monkeypatch.setattr(client.app.state.stream, "_factory", lambda: simulator)

    assert client.get("/api/stream/status").json()["running"] is False
    started = client.post("/api/stream/start", json={"interval_seconds": 0.1})
    assert started.status_code == 200
    assert started.json()["interval_seconds"] == 0.1
    assert client.post("/api/stream/start").status_code == 409
    assert client.post("/api/stream/stop").json()["running"] is False
    assert client.post("/api/stream/stop").status_code == 409


def test_stream_interval_is_validated(client):
    assert client.post("/api/stream/start", json={"interval_seconds": 0}).status_code == 422


def test_swagger_ui_is_available(client):
    assert client.get("/docs").status_code == 200

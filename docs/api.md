# API usage

Base URL: `http://localhost:8000`. Swagger UI at `/docs` lets you try every endpoint. Timestamps need a time zone and come back in UTC. The responses below were copied from a running server; long ones are shortened with `...`.

## Observation fields

| Field | Type | Rule |
|---|---|---|
| `sensor_id` | text | 1 to 64 letters, digits, `_` or `-` |
| `timestamp` | ISO 8601 with time zone | At most 5 minutes in the future |
| `temperature` | number or null | -50 to 250 °C |
| `pressure` | number or null | 0 to 50 bar |
| `voltage` | number or null | 0 to 500 V |
| `current` | number or null | 0 to 100 A |
| `vibration` | number or null | 0 to 100 mm/s |
| `status` | text | `idle`, `running` or `high_load` |

At least one reading must be present. Unknown fields are rejected.

## POST /api/predict

```bash
curl -X POST http://localhost:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"sensor_id": "LAB-TEST", "timestamp": "2026-01-05T12:00:00Z",
       "temperature": 44.1, "pressure": 4.02, "voltage": 226.9,
       "current": 8.05, "vibration": 1.79, "status": "running"}'
```

```json
{
  "observation_id": 1,
  "sensor_id": "LAB-TEST",
  "timestamp": "2026-01-05T12:00:00Z",
  "temperature": 44.1,
  "pressure": 4.02,
  "voltage": 226.9,
  "current": 8.05,
  "vibration": 1.79,
  "status": "running",
  "is_anomaly": false,
  "anomaly_score": -0.15602078979510597,
  "predicted_at": "2026-12-28T22:46:59.254694Z",
  "model_version": "isolation_forest-2026-12-28T22:25:56.155433+00:00",
  "duplicate": false
}
```

A score above 0 is an anomaly. Sending the same sensor and timestamp again returns the stored result with `"duplicate": true`.

## POST /api/predict/batch

Takes 1 to 1,000 observations. If one is invalid, none is stored.

```bash
curl -X POST http://localhost:8000/api/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"observations": [
        {"sensor_id": "LAB-TEST", "timestamp": "2026-01-05T12:00:10Z",
         "temperature": 44.1, "pressure": 4.02, "voltage": 226.9,
         "current": 8.05, "vibration": 1.79, "status": "running"},
        {"sensor_id": "LAB-TEST", "timestamp": "2026-01-05T12:00:20Z",
         "temperature": 44.1, "pressure": 4.02, "voltage": null,
         "current": 8.05, "vibration": 1.79, "status": "idle"}]}'
```

```json
{
  "count": 2,
  "anomalies": 1,
  "results": [
    {"observation_id": 2, "is_anomaly": false, "anomaly_score": -0.15602078979510597, ...},
    {"observation_id": 3, "is_anomaly": true, "anomaly_score": 0.20473581904599758, ...}
  ]
}
```

The second observation has almost the same readings as the first, but a pump that reports `idle` should not draw 8 A.

## GET /api/anomalies and GET /api/observations

Both return the newest records first.

| Parameter | Meaning |
|---|---|
| `sensor_id` | Exact match |
| `start`, `end` | Time range, both ends included |
| `min_score` | Lowest score to return (`/api/anomalies` only) |
| `limit` | 1 to 5,000, default 100 |
| `offset` | Records to skip, default 0 |

```bash
curl "http://localhost:8000/api/anomalies?sensor_id=LAB-TEST&start=2026-01-05T00:00:00Z&min_score=0.05&limit=10"
```

```json
{
  "total": 1,
  "items": [
    {"observation_id": 3, "sensor_id": "LAB-TEST", "timestamp": "2026-01-05T12:00:20Z", "is_anomaly": true, ...}
  ]
}
```

`total` counts every match, even those beyond `limit`. In a URL, write an offset such as `+02:00` as `%2B02:00`.

## GET /api/summary

```json
{
  "total_observations": 3,
  "total_anomalies": 1,
  "latest_timestamp": "2026-01-05T12:00:20Z",
  "sensor_ids": ["LAB-TEST"]
}
```

## Stream control

```bash
curl -X POST http://localhost:8000/api/stream/start \
  -H "Content-Type: application/json" -d '{"interval_seconds": 0.5}'
curl http://localhost:8000/api/stream/status
curl -X POST http://localhost:8000/api/stream/stop
```

All three return the same structure:

```json
{
  "running": true,
  "interval_seconds": 0.5,
  "started_at": "2026-12-28T22:46:59.329238Z",
  "observations_sent": 0,
  "observations_dropped": 0,
  "retries": 0,
  "last_error": null
}
```

The interval may be 0.1 to 60 seconds. Without a body, `start` uses the configured default. Starting a running simulator returns 409, and so does stopping an idle one:

```json
{"detail": "The simulation is already running"}
```

## GET /health

```json
{
  "status": "ok",
  "database": true,
  "model_version": "isolation_forest-2026-12-28T22:25:56.155433+00:00"
}
```

`degraded` means that the database does not answer or that no model is loaded. The HTTP status is 200 in both cases.

## GET /api/metrics

Returns the last offline evaluation as JSON: dataset size, metrics per algorithm, recall by fault type, speed and contamination sensitivity. [evaluation_results.md](evaluation_results.md) shows the same content as tables.

## Validation errors

FastAPI names the field and the reason:

```json
{
  "detail": [
    {
      "type": "literal_error",
      "loc": ["body", "status"],
      "msg": "Input should be 'idle', 'running' or 'high_load'",
      "input": "exploded",
      "ctx": {"expected": "'idle', 'running' or 'high_load'"}
    }
  ]
}
```

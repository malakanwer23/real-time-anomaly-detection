# Architecture

## Modules

| Module | Responsibility | Depends on |
|---|---|---|
| `simulator/plant.py`, `faults.py`, `fleet.py` | Pump physics, fault injection, datasets | NumPy, Pandas |
| `simulator/stream_generator.py` | Sends live observations and handles failures | `fleet`, HTTP |
| `app/processing/` | Column definitions, cleaning, features | Pandas |
| `ml/detectors.py` | Estimators and the saved artifact | `processing`, scikit-learn |
| `ml/training.py`, `evaluation.py` | Offline training and measurement | `detectors` |
| `app/database/` | Schema and all SQL | `sqlite3` |
| `app/services/` | Scoring workflow, stream control, report access | `ml`, `database`, `simulator` |
| `app/api/` | Routes and Pydantic schemas | `services`, `database` |
| `app/core/` | Settings and error types | Pydantic |
| `dashboard/` | Pages, charts and the API client | HTTP; column names from `processing` |

The dashboard never opens the database or the model. Everything it shows comes through the API.

## Scoring a request

```mermaid
sequenceDiagram
    participant C as Client
    participant R as Route
    participant S as DetectionService
    participant D as Repository
    participant M as AnomalyDetector
    C->>R: POST /api/predict/batch
    R->>R: Validate with Pydantic
    R->>S: process(observations)
    S->>D: Which are already stored?
    S->>D: Read recent history per sensor
    S->>M: predict(history + new rows)
    M-->>S: Scores and flags
    S->>D: Save in one transaction
    S-->>R: Results in request order
    R-->>C: 200 with predictions
```

## Decisions

### History comes from the database

Rolling features need earlier readings. Keeping them in memory would be faster, but a restart would lose them and late observations would corrupt the window. Reading 15 rows through an index costs little, and a late observation is scored against its own past. A test streams 180 rows one by one and checks that the scores equal an offline run.

### Duplicates return the stored result

A response can get lost after the server has saved the data. The simulator then sends the same batch again. `(sensor_id, timestamp)` is unique, so the service finds the stored rows and returns them with `duplicate: true`. If the resent readings differ, the first version stays.

### The simulator uses HTTP although it runs inside the API process

`POST /api/stream/start` starts a thread that posts to the API's own address. A direct function call would be shorter but would skip validation, and the retry logic would have nothing to handle. The same class also works as a separate program.

### Connection errors are retried, rejected requests are not

A refused connection or a 5xx answer may be temporary. The simulator tries up to five times with pauses of 0.5, 1, 2 and 4 seconds, then drops the batch and counts it. A 4xx answer means the request is wrong, and sending it again would not help. Stopping the simulator ends a pause immediately.

### SQLite without an ORM

Three tables and a handful of queries do not need one. All SQL is in `repository.py`, values always travel as parameters, and each call opens a short connection. Write-ahead logging lets the dashboard read while the stream writes.

### One lock around scoring

FastAPI runs these routes in several threads. Without a lock, two requests could both find an observation missing and both try to insert it. The unique constraint would still protect the data, but one client would get an error. The lock works within one process only.

### Models are not committed

The artifacts are rebuilt from the sample data and a fixed seed in under a minute. joblib files are also tied to a scikit-learn version and can run code when loaded, which makes them a poor fit for a public repository. The loader refuses a file made with another version.

## Database

| Table | One row per | Notes |
|---|---|---|
| `models` | Trained model version | Parameters stored as JSON |
| `observations` | Sensor and timestamp | Raw readings; a missing one stays `NULL` even when it was imputed for scoring |
| `predictions` | Observation | Refers to the observation and the model |

An observation is scored once, by the model active at that time. Its score stays the same after retraining, and `model_version` shows where it came from. The README contains the ER diagram.

Timestamps are UTC text with a fixed width, so sorting the text sorts by time.

## Errors

| Situation | Status |
|---|---|
| Invalid body or query | 422 |
| Simulator already running, or not running | 409 |
| No model or no evaluation report | 503 |

Services raise their own error types, and `app/main.py` maps them to status codes. Without a model the API still starts, reports `degraded` and serves stored data.

## Docker

Both services use one image with different commands. Training happens during the build, so the model always matches the installed scikit-learn. The containers run as an unprivileged user, a named volume keeps the database, and the dashboard waits until the backend is healthy.

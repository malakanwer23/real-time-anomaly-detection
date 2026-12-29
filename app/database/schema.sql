CREATE TABLE IF NOT EXISTS models (
    id            INTEGER PRIMARY KEY,
    version       TEXT NOT NULL UNIQUE,
    algorithm     TEXT NOT NULL,
    parameters    TEXT NOT NULL,          -- JSON
    trained_at    TEXT NOT NULL,
    training_rows INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS observations (
    id          INTEGER PRIMARY KEY,
    sensor_id   TEXT NOT NULL,
    timestamp   TEXT NOT NULL,            -- UTC, fixed-width ISO 8601
    temperature REAL,
    pressure    REAL,
    voltage     REAL,
    current     REAL,
    vibration   REAL,
    status      TEXT NOT NULL CHECK (status IN ('idle', 'running', 'high_load')),
    received_at TEXT NOT NULL,
    UNIQUE (sensor_id, timestamp)         -- also the index for history lookups
);

CREATE INDEX IF NOT EXISTS idx_observations_timestamp ON observations (timestamp);

CREATE TABLE IF NOT EXISTS predictions (
    id             INTEGER PRIMARY KEY,
    observation_id INTEGER NOT NULL UNIQUE REFERENCES observations (id) ON DELETE CASCADE,
    model_id       INTEGER NOT NULL REFERENCES models (id),
    is_anomaly     INTEGER NOT NULL CHECK (is_anomaly IN (0, 1)),
    anomaly_score  REAL NOT NULL,
    predicted_at   TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_predictions_anomaly ON predictions (is_anomaly);

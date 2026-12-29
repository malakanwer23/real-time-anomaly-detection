"""All SQL lives here. Other modules call these methods and never see a query."""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from app.processing.schema import INPUT_COLUMNS, READING_COLUMNS

SCHEMA_PATH = Path(__file__).with_name("schema.sql")

_READINGS = ", ".join(f"o.{column}" for column in READING_COLUMNS)
_SELECT_RECORD = f"""
    SELECT o.id AS observation_id, o.sensor_id, o.timestamp, {_READINGS}, o.status,
           p.is_anomaly, p.anomaly_score, p.predicted_at, m.version AS model_version
    FROM observations o
    JOIN predictions p ON p.observation_id = o.id
    JOIN models m ON m.id = p.model_id
"""


def to_db_time(moment: datetime) -> str:
    """Format as fixed-width UTC text, so text order equals time order."""
    return moment.astimezone(UTC).isoformat(timespec="microseconds")


class MonitoringRepository:
    """Stores observations with their predictions and reads them back."""

    def __init__(self, database_path: Path) -> None:
        """Create the database file and its tables if needed."""
        self.database_path = database_path
        database_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            # Write-ahead logging lets the dashboard read while the stream writes.
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Open a short-lived connection. Commit on success, roll back on error."""
        connection = sqlite3.connect(self.database_path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def ping(self) -> bool:
        """Return whether the database answers a trivial query."""
        try:
            with self._connect() as connection:
                connection.execute("SELECT 1 FROM observations LIMIT 1")
            return True
        except sqlite3.Error:
            return False

    def register_model(
        self, version: str, algorithm: str, parameters: dict, trained_at: str, training_rows: int
    ) -> int:
        """Record a model version once and return its ID."""
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO models (version, algorithm, parameters, trained_at, training_rows) "
                "VALUES (?, ?, ?, ?, ?) ON CONFLICT (version) DO NOTHING",
                (version, algorithm, json.dumps(parameters), trained_at, training_rows),
            )
            row = connection.execute("SELECT id FROM models WHERE version = ?", (version,)).fetchone()
            return row["id"]

    def save_scored(self, observations: list[dict], scores: list[dict], model_id: int) -> None:
        """Insert observations and their predictions in one transaction.

        Either every row is stored or none is. A repeated (sensor_id, timestamp)
        raises `sqlite3.IntegrityError`.
        """
        now = to_db_time(datetime.now(UTC))
        columns = [*INPUT_COLUMNS, "received_at"]
        placeholders = ", ".join("?" for _ in columns)
        with self._connect() as connection:
            for observation, score in zip(observations, scores, strict=True):
                values = [observation[column] for column in INPUT_COLUMNS]
                values[INPUT_COLUMNS.index("timestamp")] = to_db_time(observation["timestamp"])
                cursor = connection.execute(
                    f"INSERT INTO observations ({', '.join(columns)}) VALUES ({placeholders})",
                    [*values, now],
                )
                connection.execute(
                    "INSERT INTO predictions "
                    "(observation_id, model_id, is_anomaly, anomaly_score, predicted_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (cursor.lastrowid, model_id, int(score["is_anomaly"]), float(score["score"]), now),
                )

    def find(self, sensor_id: str, timestamp: datetime) -> dict | None:
        """Return one stored record, or None."""
        with self._connect() as connection:
            row = connection.execute(
                f"{_SELECT_RECORD} WHERE o.sensor_id = ? AND o.timestamp = ?",
                (sensor_id, to_db_time(timestamp)),
            ).fetchone()
        return _to_record(row) if row else None

    def context_rows(self, sensor_id: str, start: datetime, end: datetime, before: int) -> list[dict]:
        """Return stored readings in [start, end] plus the `before` rows preceding them."""
        columns = ", ".join(INPUT_COLUMNS)
        with self._connect() as connection:
            rows = connection.execute(
                f"SELECT * FROM (SELECT {columns} FROM observations "
                "WHERE sensor_id = ? AND timestamp < ? ORDER BY timestamp DESC LIMIT ?) "
                f"UNION ALL SELECT {columns} FROM observations "
                "WHERE sensor_id = ? AND timestamp BETWEEN ? AND ?",
                (sensor_id, to_db_time(start), before, sensor_id, to_db_time(start), to_db_time(end)),
            ).fetchall()
        return [{**dict(row), "timestamp": datetime.fromisoformat(row["timestamp"])} for row in rows]

    def list_records(
        self,
        *,
        sensor_id: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        only_anomalies: bool = False,
        min_score: float | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[int, list[dict]]:
        """Return the number of matching records and one page, newest first."""
        conditions: list[str] = []
        values: list = []
        # The conditions are fixed strings. User input only travels as parameters.
        if sensor_id is not None:
            conditions.append("o.sensor_id = ?")
            values.append(sensor_id)
        if start is not None:
            conditions.append("o.timestamp >= ?")
            values.append(to_db_time(start))
        if end is not None:
            conditions.append("o.timestamp <= ?")
            values.append(to_db_time(end))
        if only_anomalies:
            conditions.append("p.is_anomaly = 1")
        if min_score is not None:
            conditions.append("p.anomaly_score >= ?")
            values.append(min_score)
        where = f" WHERE {' AND '.join(conditions)}" if conditions else ""

        with self._connect() as connection:
            total = connection.execute(
                f"SELECT COUNT(*) FROM observations o JOIN predictions p ON p.observation_id = o.id{where}",
                values,
            ).fetchone()[0]
            rows = connection.execute(
                f"{_SELECT_RECORD}{where} ORDER BY o.timestamp DESC, o.sensor_id LIMIT ? OFFSET ?",
                [*values, limit, offset],
            ).fetchall()
        return total, [_to_record(row) for row in rows]

    def summary(self) -> dict:
        """Return totals for the dashboard overview."""
        with self._connect() as connection:
            totals = connection.execute(
                "SELECT COUNT(*) AS total_observations, "
                "(SELECT COUNT(*) FROM predictions WHERE is_anomaly = 1) AS total_anomalies, "
                "MAX(timestamp) AS latest_timestamp FROM observations"
            ).fetchone()
            sensors = connection.execute(
                "SELECT DISTINCT sensor_id FROM observations ORDER BY sensor_id"
            ).fetchall()
        return {**dict(totals), "sensor_ids": [row["sensor_id"] for row in sensors]}


def _to_record(row: sqlite3.Row) -> dict:
    record = dict(row)
    record["is_anomaly"] = bool(record["is_anomaly"])
    return record

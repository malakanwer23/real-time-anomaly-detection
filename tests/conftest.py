"""Shared fixtures. Every test that needs a database gets its own temporary file."""

from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.database.repository import MonitoringRepository
from app.main import create_app
from app.processing.cleaning import clean_observations
from ml.training import train_detector
from simulator.fleet import generate_dataset

START = datetime(2026, 1, 5, 12, 0, tzinfo=UTC)


@pytest.fixture(scope="session")
def artifacts_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("artifacts")


@pytest.fixture(scope="session")
def ml_settings(artifacts_dir):
    """Smaller models than in production, to keep the tests fast."""
    return Settings(_env_file=None, artifacts_dir=artifacts_dir, iforest_n_estimators=50)


@pytest.fixture(scope="session")
def raw_dataset() -> pd.DataFrame:
    return generate_dataset(steps=1200, sensor_count=3, seed=1)


@pytest.fixture(scope="session")
def dataset(raw_dataset) -> pd.DataFrame:
    return clean_observations(raw_dataset)[0]


@pytest.fixture(scope="session")
def detector(dataset, ml_settings):
    detector = train_detector("isolation_forest", dataset, ml_settings)
    detector.save(ml_settings.artifacts_dir)
    return detector


@pytest.fixture
def repository(tmp_path) -> MonitoringRepository:
    return MonitoringRepository(tmp_path / "test.db")


@pytest.fixture
def api_settings(ml_settings, detector, tmp_path) -> Settings:
    return ml_settings.model_copy(update={"database_path": tmp_path / "api.db"})


@pytest.fixture
def client(api_settings):
    with TestClient(create_app(api_settings)) as test_client:
        yield test_client


@pytest.fixture
def make_observation():
    """Return a function that builds a normal observation at `step` * 10 seconds."""

    def build(step: int = 0, **changes) -> dict:
        observation = {
            "sensor_id": "PUMP-01",
            "timestamp": START + timedelta(seconds=10 * step),
            "temperature": 45.0,
            "pressure": 4.0,
            "voltage": 226.8,
            "current": 8.0,
            "vibration": 1.8,
            "status": "running",
        }
        return {**observation, **changes}

    return build


@pytest.fixture
def make_payload(make_observation):
    """Like `make_observation`, but ready to send as JSON."""

    def build(step: int = 0, **changes) -> dict:
        observation = make_observation(step, **changes)
        if isinstance(observation["timestamp"], datetime):
            observation["timestamp"] = observation["timestamp"].isoformat()
        return observation

    return build

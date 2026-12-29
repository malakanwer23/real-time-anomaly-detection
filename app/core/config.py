"""Application settings, read from environment variables or a local .env file."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Every value that may differ between machines or experiments."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Paths
    database_path: Path = PROJECT_ROOT / "var" / "monitoring.db"
    artifacts_dir: Path = PROJECT_ROOT / "ml" / "artifacts"
    sample_data_path: Path = PROJECT_ROOT / "data" / "sample" / "pump_telemetry.csv"

    # Machine learning
    active_model: Literal["isolation_forest", "lof"] = "isolation_forest"
    random_seed: int = 42
    train_fraction: float = Field(0.6, gt=0.1, lt=0.9)
    rolling_window: int = Field(12, ge=2)
    contamination: float = Field(0.03, gt=0, le=0.5)
    iforest_n_estimators: int = Field(200, ge=1)
    iforest_max_samples: int = Field(256, ge=2)
    lof_n_neighbors: int = Field(35, ge=1)

    # Streaming simulator
    stream_backend_url: str = "http://127.0.0.1:8000"
    stream_default_interval_seconds: float = Field(1.0, ge=0.1, le=60)
    stream_sensor_count: int = Field(4, ge=1, le=50)

    log_level: str = "INFO"

    @property
    def evaluation_report_path(self) -> Path:
        """JSON report written by the evaluation step and served by the API."""
        return self.artifacts_dir / "evaluation.json"


@lru_cache
def get_settings() -> Settings:
    """Return one shared settings object per process."""
    return Settings()

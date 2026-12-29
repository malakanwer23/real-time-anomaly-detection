"""Health check and model evaluation metrics."""

from typing import Any

from fastapi import APIRouter

from app.api.dependencies import DetectionDep, RepositoryDep, SettingsDep
from app.api.schemas.system import HealthOut
from app.services.reporting import load_evaluation_report

router = APIRouter(tags=["system"])


@router.get("/health")
def health(repository: RepositoryDep, detection: DetectionDep) -> HealthOut:
    """Report whether the database answers and a model is loaded."""
    database = repository.ping()
    return HealthOut(
        status="ok" if database and detection.model_loaded else "degraded",
        database=database,
        model_version=detection.detector.version if detection.detector else None,
    )


@router.get("/api/metrics")
def metrics(settings: SettingsDep) -> dict[str, Any]:
    """Return the report of the last offline evaluation."""
    return load_evaluation_report(settings.evaluation_report_path)

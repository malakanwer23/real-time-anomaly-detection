"""Scoring endpoints."""

from fastapi import APIRouter

from app.api.dependencies import DetectionDep
from app.api.schemas.observation import BatchIn, BatchOut, ObservationIn, PredictionOut

router = APIRouter(prefix="/api/predict", tags=["predictions"])


@router.post("")
def predict(observation: ObservationIn, detection: DetectionDep) -> PredictionOut:
    """Score and store one observation."""
    return PredictionOut(**detection.process([observation.model_dump()])[0])


@router.post("/batch")
def predict_batch(batch: BatchIn, detection: DetectionDep) -> BatchOut:
    """Score and store up to 1000 observations in one transaction."""
    results = detection.process([item.model_dump() for item in batch.observations])
    return BatchOut(
        count=len(results),
        anomalies=sum(result["is_anomaly"] for result in results),
        results=[PredictionOut(**result) for result in results],
    )

"""Endpoints that read stored observations and anomalies."""

from typing import Annotated

from fastapi import APIRouter, HTTPException, Query
from pydantic import AwareDatetime

from app.api.dependencies import RepositoryDep
from app.api.schemas.observation import RecordOut, RecordPage, SummaryOut

router = APIRouter(prefix="/api", tags=["records"])

Limit = Annotated[int, Query(ge=1, le=5000)]
Offset = Annotated[int, Query(ge=0)]


def _check_range(start: AwareDatetime | None, end: AwareDatetime | None) -> None:
    if start is not None and end is not None and start > end:
        raise HTTPException(status_code=422, detail="start must not be later than end")


@router.get("/observations")
def list_observations(
    repository: RepositoryDep,
    sensor_id: str | None = None,
    start: AwareDatetime | None = None,
    end: AwareDatetime | None = None,
    limit: Limit = 100,
    offset: Offset = 0,
) -> RecordPage:
    """Return processed observations, newest first."""
    _check_range(start, end)
    total, items = repository.list_records(
        sensor_id=sensor_id, start=start, end=end, limit=limit, offset=offset
    )
    return RecordPage(total=total, items=[RecordOut(**item) for item in items])


@router.get("/anomalies")
def list_anomalies(
    repository: RepositoryDep,
    sensor_id: str | None = None,
    start: AwareDatetime | None = None,
    end: AwareDatetime | None = None,
    min_score: float | None = None,
    limit: Limit = 100,
    offset: Offset = 0,
) -> RecordPage:
    """Return detected anomalies, newest first."""
    _check_range(start, end)
    total, items = repository.list_records(
        sensor_id=sensor_id,
        start=start,
        end=end,
        min_score=min_score,
        only_anomalies=True,
        limit=limit,
        offset=offset,
    )
    return RecordPage(total=total, items=[RecordOut(**item) for item in items])


@router.get("/summary")
def summary(repository: RepositoryDep) -> SummaryOut:
    """Return totals for the dashboard overview."""
    return SummaryOut(**repository.summary())

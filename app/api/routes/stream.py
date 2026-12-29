"""Endpoints that control the simulator."""

from fastapi import APIRouter

from app.api.dependencies import SettingsDep, StreamDep
from app.api.schemas.system import StreamStartIn, StreamStatusOut

router = APIRouter(prefix="/api/stream", tags=["stream"])


@router.get("/status")
def stream_status(stream: StreamDep) -> StreamStatusOut:
    """Return whether the simulation runs, and its counters."""
    return StreamStatusOut(**stream.status())


@router.post("/start")
def start_stream(
    stream: StreamDep, settings: SettingsDep, options: StreamStartIn | None = None
) -> StreamStatusOut:
    """Start the simulation. Returns 409 if it is already running."""
    interval = options.interval_seconds if options else None
    return StreamStatusOut(**stream.start(interval or settings.stream_default_interval_seconds))


@router.post("/stop")
def stop_stream(stream: StreamDep) -> StreamStatusOut:
    """Stop the simulation. Returns 409 if it is not running."""
    return StreamStatusOut(**stream.stop())

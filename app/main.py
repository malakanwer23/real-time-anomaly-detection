"""Creates the FastAPI application and wires its parts together."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import partial

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api.routes import predictions, records, stream, system
from app.core.config import Settings, get_settings
from app.core.errors import ModelUnavailableError, ReportUnavailableError, StreamStateError
from app.database.repository import MonitoringRepository
from app.services.detection import DetectionService
from app.services.stream import StreamService
from ml.detectors import AnomalyDetector
from simulator.stream_generator import create_simulator

logger = logging.getLogger(__name__)

ERROR_STATUS_CODES: dict[type[Exception], int] = {
    ModelUnavailableError: 503,
    ReportUnavailableError: 503,
    StreamStateError: 409,
}


def _load_detector(settings: Settings) -> AnomalyDetector | None:
    """Load the active model. Without one the API starts in a degraded state."""
    try:
        return AnomalyDetector.load(settings.artifacts_dir, settings.active_model)
    except (FileNotFoundError, RuntimeError) as error:
        logger.error("Starting without a model: %s", error)
        return None


async def _handle_domain_error(_request: Request, error: Exception) -> JSONResponse:
    return JSONResponse(status_code=ERROR_STATUS_CODES[type(error)], content={"detail": str(error)})


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build an application. Tests pass their own settings."""
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        repository = MonitoringRepository(settings.database_path)
        app.state.settings = settings
        app.state.repository = repository
        app.state.detection = DetectionService(repository, _load_detector(settings))
        app.state.stream = StreamService(
            partial(create_simulator, settings.stream_backend_url, settings.stream_sensor_count)
        )
        yield
        app.state.stream.shutdown()

    logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    app = FastAPI(
        title="Real-Time Anomaly Detection for Scientific Data",
        description="Scores simulated pump telemetry and stores the results.",
        version="1.0.0",
        lifespan=lifespan,
    )
    for module in (system, predictions, records, stream):
        app.include_router(module.router)
    for error_type in ERROR_STATUS_CODES:
        app.add_exception_handler(error_type, _handle_domain_error)
    return app


app = create_app()

"""Hands shared objects, created at startup, to the route functions."""

from typing import Annotated

from fastapi import Depends, Request

from app.core.config import Settings
from app.database.repository import MonitoringRepository
from app.services.detection import DetectionService
from app.services.stream import StreamService


def _settings(request: Request) -> Settings:
    return request.app.state.settings


def _repository(request: Request) -> MonitoringRepository:
    return request.app.state.repository


def _detection(request: Request) -> DetectionService:
    return request.app.state.detection


def _stream(request: Request) -> StreamService:
    return request.app.state.stream


SettingsDep = Annotated[Settings, Depends(_settings)]
RepositoryDep = Annotated[MonitoringRepository, Depends(_repository)]
DetectionDep = Annotated[DetectionService, Depends(_detection)]
StreamDep = Annotated[StreamService, Depends(_stream)]

"""Scores incoming observations and stores the results."""

import logging
import threading

import pandas as pd

from app.core.errors import ModelUnavailableError
from app.database.repository import MonitoringRepository
from app.processing.cleaning import clean_observations
from app.processing.schema import INPUT_COLUMNS, READING_COLUMNS
from ml.detectors import AnomalyDetector

logger = logging.getLogger(__name__)


class DetectionService:
    """Connects the trained detector with the database."""

    def __init__(self, repository: MonitoringRepository, detector: AnomalyDetector | None) -> None:
        """Register the detector's version so predictions can refer to it."""
        self.repository = repository
        self.detector = detector
        # Reading history, scoring and saving must not interleave between requests.
        self._lock = threading.Lock()
        self._model_id: int | None = None
        if detector is not None:
            self._model_id = repository.register_model(
                detector.version,
                detector.algorithm,
                detector.parameters,
                detector.trained_at,
                detector.training_rows,
            )

    @property
    def model_loaded(self) -> bool:
        """Whether predictions are possible."""
        return self.detector is not None

    def process(self, observations: list[dict]) -> list[dict]:
        """Score and store observations. Results follow the input order.

        An observation whose sensor and timestamp are already known is not scored
        again. The stored result is returned with `duplicate` set to True, which
        makes it safe for a client to resend after a lost response.
        """
        if self.detector is None:
            raise ModelUnavailableError("No trained model is loaded. Run: python -m scripts.bootstrap")

        with self._lock:
            new: dict[tuple, dict] = {}
            for observation in observations:
                key = (observation["sensor_id"], observation["timestamp"])
                if key not in new and self.repository.find(*key) is None:
                    new[key] = observation
            if new:
                self._score_and_save(list(new.values()))

            results = []
            for observation in observations:
                key = (observation["sensor_id"], observation["timestamp"])
                # pop: only the first occurrence in this request counts as new.
                is_new = new.pop(key, None) is not None
                results.append({**self.repository.find(*key), "duplicate": not is_new})
        return results

    def _score_and_save(self, new: list[dict]) -> None:
        frame = pd.DataFrame(new, columns=INPUT_COLUMNS)
        context: list[dict] = []
        for sensor_id, times in frame.groupby("sensor_id")["timestamp"]:
            context += self.repository.context_rows(
                sensor_id, times.min(), times.max(), self.detector.preprocessor.history_length
            )
        if context:
            frame = pd.concat([frame, pd.DataFrame(context, columns=INPUT_COLUMNS)], ignore_index=True)
        # A channel that is entirely missing would otherwise have type "object".
        frame[READING_COLUMNS] = frame[READING_COLUMNS].astype(float)

        # The API has already validated the values. Cleaning again keeps the live
        # path identical to the offline one.
        cleaned, _ = clean_observations(frame)
        predictions = self.detector.predict(cleaned)
        by_key = {
            (sensor, time.to_pydatetime()): {"score": score, "is_anomaly": flag}
            for sensor, time, score, flag in zip(
                cleaned["sensor_id"],
                cleaned["timestamp"],
                predictions["score"],
                predictions["is_anomaly"],
                strict=True,
            )
        }
        scores = [by_key[(row["sensor_id"], row["timestamp"])] for row in new]
        self.repository.save_scored(new, scores, self._model_id)
        for row, score in zip(new, scores, strict=True):
            if score["is_anomaly"]:
                logger.info(
                    "Anomaly on %s at %s (score %.3f)", row["sensor_id"], row["timestamp"], score["score"]
                )

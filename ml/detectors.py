"""The anomaly detectors and the artifact that packages them for serving."""

from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from app.core.config import Settings
from app.processing.features import TelemetryPreprocessor

ALGORITHMS = ("isolation_forest", "lof")


def build_estimator(algorithm: str, settings: Settings):
    """Create an untrained scikit-learn estimator from the settings."""
    if algorithm == "isolation_forest":
        # Trees split one feature at a time, so feature scale does not matter.
        return IsolationForest(
            n_estimators=settings.iforest_n_estimators,
            max_samples=settings.iforest_max_samples,
            contamination=settings.contamination,
            random_state=settings.random_seed,
        )
    if algorithm == "lof":
        # LOF compares distances, so every feature needs a similar scale.
        # novelty=True allows scoring of data that was not part of training.
        return make_pipeline(
            StandardScaler(),
            LocalOutlierFactor(
                n_neighbors=settings.lof_n_neighbors,
                contamination=settings.contamination,
                novelty=True,
            ),
        )
    raise ValueError(f"Unknown algorithm {algorithm!r}; choose from {ALGORITHMS}")


@dataclass
class AnomalyDetector:
    """A fitted preprocessor and estimator that are always used together."""

    algorithm: str
    preprocessor: TelemetryPreprocessor
    estimator: object
    parameters: dict
    training_rows: int
    trained_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    sklearn_version: str = sklearn.__version__

    @property
    def version(self) -> str:
        """Identifier stored with every prediction."""
        return f"{self.algorithm}-{self.trained_at}"

    def score_features(self, features: pd.DataFrame) -> np.ndarray:
        """Return scores where higher means more unusual and above 0 is an anomaly.

        scikit-learn uses the opposite sign, so it is flipped here once.
        """
        return -self.estimator.decision_function(features)

    def predict(self, observations: pd.DataFrame) -> pd.DataFrame:
        """Score cleaned observations. Returns `score` and `is_anomaly` columns.

        Include earlier rows of the same sensors to give the rolling features
        their context.
        """
        if observations.empty:
            return pd.DataFrame({"score": pd.Series(dtype=float), "is_anomaly": pd.Series(dtype=bool)})
        scores = self.score_features(self.preprocessor.transform(observations))
        return pd.DataFrame({"score": scores, "is_anomaly": scores > 0}, index=observations.index)

    def save(self, directory: Path) -> Path:
        """Write the detector to `<directory>/<algorithm>.joblib`."""
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.algorithm}.joblib"
        joblib.dump(self, path)
        return path

    @classmethod
    def load(cls, directory: Path, algorithm: str) -> "AnomalyDetector":
        """Load a saved detector.

        joblib files can run code when opened, so load only files you created.
        """
        path = directory / f"{algorithm}.joblib"
        if not path.exists():
            raise FileNotFoundError(f"No model at {path}. Run: python -m scripts.bootstrap")
        detector = joblib.load(path)
        if detector.sklearn_version != sklearn.__version__:
            raise RuntimeError(
                f"{path} was trained with scikit-learn {detector.sklearn_version}, but "
                f"{sklearn.__version__} is installed. Run: python -m scripts.bootstrap"
            )
        return detector

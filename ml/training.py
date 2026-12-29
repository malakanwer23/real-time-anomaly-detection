"""Loads data, splits it by time and trains the detectors."""

from pathlib import Path

import pandas as pd

from app.core.config import Settings, get_settings
from app.processing.cleaning import CleaningReport, clean_observations
from app.processing.features import TelemetryPreprocessor
from app.processing.schema import LABEL_COLUMNS
from ml.detectors import ALGORITHMS, AnomalyDetector, build_estimator


def load_split(path: Path, train_fraction: float) -> tuple[pd.DataFrame, pd.DataFrame, CleaningReport]:
    """Return cleaned training rows, later evaluation rows and the cleaning report.

    The split is chronological. A random split would put neighbouring readings
    from the same fault on both sides and make the results look too good.
    """
    frame, report = clean_observations(pd.read_csv(path))
    times = frame["timestamp"].drop_duplicates().sort_values()
    boundary = times.iloc[int(len(times) * train_fraction)]
    train = frame[frame["timestamp"] < boundary].reset_index(drop=True)
    evaluation = frame[frame["timestamp"] >= boundary].reset_index(drop=True)
    return train, evaluation, report


def train_detector(algorithm: str, train: pd.DataFrame, settings: Settings) -> AnomalyDetector:
    """Fit the preprocessor and one estimator on training rows, without labels."""
    unlabelled = train.drop(columns=LABEL_COLUMNS, errors="ignore")
    preprocessor = TelemetryPreprocessor(window=settings.rolling_window).fit(unlabelled)
    estimator = build_estimator(algorithm, settings)
    estimator.fit(preprocessor.transform(unlabelled))
    parameters = {"contamination": settings.contamination, "window": preprocessor.window}
    if algorithm == "isolation_forest":
        parameters |= {
            "n_estimators": settings.iforest_n_estimators,
            "max_samples": settings.iforest_max_samples,
            "random_state": settings.random_seed,
        }
    else:
        parameters |= {"n_neighbors": settings.lof_n_neighbors}
    return AnomalyDetector(algorithm, preprocessor, estimator, parameters, len(unlabelled))


def main() -> None:
    """Train and save every algorithm."""
    settings = get_settings()
    train, _, report = load_split(settings.sample_data_path, settings.train_fraction)
    print(f"Cleaning: {report.to_dict()}")
    for algorithm in ALGORITHMS:
        detector = train_detector(algorithm, train, settings)
        path = detector.save(settings.artifacts_dir)
        size = path.stat().st_size / 1e6
        print(f"Trained {algorithm} on {detector.training_rows} rows -> {path} ({size:.1f} MB)")


if __name__ == "__main__":
    main()

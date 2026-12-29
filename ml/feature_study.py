"""Compares feature sets on development data that the evaluation never uses.

The sample dataset uses seed 42. This study generates datasets with other seeds,
so choosing features here does not tune the model on the evaluation rows.
"""

import pandas as pd

from app.core.config import get_settings
from app.processing.cleaning import clean_observations
from app.processing.features import (
    DEVIATION_FEATURES,
    FEATURE_COLUMNS,
    SUMMARY_FEATURES,
    TelemetryPreprocessor,
)
from app.processing.schema import READING_COLUMNS
from ml.detectors import ALGORITHMS, build_estimator
from ml.evaluation import classification_metrics
from simulator.fleet import generate_dataset

DEVELOPMENT_SEEDS = (7, 8, 9)


def feature_sets(frame: pd.DataFrame, preprocessor: TelemetryPreprocessor) -> dict[str, pd.DataFrame]:
    """Build every candidate feature set for one table."""
    engineered = preprocessor.transform(frame)
    status = pd.get_dummies(frame["status"], dtype=float)
    readings = frame[READING_COLUMNS].fillna(preprocessor.centers_.loc["running"])
    return {
        "raw readings + status": pd.concat([readings, status], axis=1),
        "deviations only": engineered[DEVIATION_FEATURES],
        "summaries only": engineered[SUMMARY_FEATURES],
        "deviations + summaries (used)": engineered[FEATURE_COLUMNS],
    }


def run_study() -> pd.DataFrame:
    """Train on each development dataset and return mean metrics per feature set."""
    settings = get_settings()
    rows = []
    for seed in DEVELOPMENT_SEEDS:
        frame, _ = clean_observations(generate_dataset(seed=seed))
        times = frame["timestamp"].drop_duplicates()
        boundary = times.iloc[int(len(times) * settings.train_fraction)]
        train, held_out = frame[frame["timestamp"] < boundary], frame[frame["timestamp"] >= boundary]
        preprocessor = TelemetryPreprocessor(window=settings.rolling_window).fit(train)
        train_sets, held_out_sets = feature_sets(train, preprocessor), feature_sets(held_out, preprocessor)
        for algorithm in ALGORITHMS:
            for name, features in train_sets.items():
                estimator = build_estimator(algorithm, settings).fit(features)
                scores = -estimator.decision_function(held_out_sets[name])
                predictions = pd.DataFrame({"score": scores, "is_anomaly": scores > 0}, index=held_out.index)
                metrics = classification_metrics(held_out["is_anomaly"], predictions)
                metrics.pop("confusion_matrix")
                rows.append({"algorithm": algorithm, "features": name, **metrics})
    return pd.DataFrame(rows).groupby(["algorithm", "features"], sort=False).mean()


if __name__ == "__main__":
    print(f"Mean over development seeds {DEVELOPMENT_SEEDS}")
    print(run_study().round(3).to_string())

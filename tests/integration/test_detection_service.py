import numpy as np
import pandas as pd
import pytest

from app.core.errors import ModelUnavailableError
from app.processing.schema import INPUT_COLUMNS
from app.services.detection import DetectionService


@pytest.fixture
def service(repository, detector):
    return DetectionService(repository, detector)


def to_observations(frame: pd.DataFrame) -> list[dict]:
    rows = frame[INPUT_COLUMNS].astype(object).where(frame[INPUT_COLUMNS].notna(), None).to_dict("records")
    return [{**row, "timestamp": row["timestamp"].to_pydatetime()} for row in rows]


def test_streamed_scores_equal_offline_scores(service, detector, dataset):
    """Scoring row by row through the database must give the offline result."""
    sample = dataset.iloc[:180]
    offline = detector.predict(sample)["score"]
    streamed = [service.process([row])[0]["anomaly_score"] for row in to_observations(sample)]
    np.testing.assert_allclose(streamed, offline, atol=1e-9)


def test_batch_scores_equal_offline_scores(service, detector, dataset):
    sample = dataset.iloc[:180]
    offline = detector.predict(sample)["score"]
    rows = to_observations(sample)
    results = service.process(rows[:100]) + service.process(rows[100:])
    np.testing.assert_allclose([result["anomaly_score"] for result in results], offline, atol=1e-9)


def test_resent_observation_returns_the_stored_result(service, make_observation):
    first = service.process([make_observation()])[0]
    second = service.process([make_observation()])[0]
    assert (first["duplicate"], second["duplicate"]) == (False, True)
    assert first["observation_id"] == second["observation_id"]
    assert service.repository.summary()["total_observations"] == 1


def test_duplicate_inside_one_batch_is_stored_once(service, make_observation):
    results = service.process([make_observation(), make_observation()])
    assert [result["duplicate"] for result in results] == [False, True]


def test_results_keep_the_request_order(service, make_observation):
    results = service.process([make_observation(3), make_observation(1), make_observation(2)])
    assert [result["timestamp"][17:19] for result in results] == ["30", "10", "20"]


def test_late_observation_only_sees_its_own_past(service, detector, make_observation):
    service.process([make_observation(step, voltage=300.0) for step in range(5, 15)])
    late = service.process([make_observation(0)])[0]
    alone = detector.predict(pd.DataFrame([make_observation(0)]))["score"].item()
    assert late["anomaly_score"] == pytest.approx(alone)


def test_channel_that_is_missing_everywhere_is_imputed(service, make_observation):
    result = service.process([make_observation(voltage=None)])[0]
    assert result["voltage"] is None
    assert np.isfinite(result["anomaly_score"])


def test_missing_model_raises(repository, make_observation):
    with pytest.raises(ModelUnavailableError):
        DetectionService(repository, None).process([make_observation()])

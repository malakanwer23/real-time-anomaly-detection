import sqlite3
from datetime import timedelta, timezone

import pytest

from tests.conftest import START


@pytest.fixture
def model_id(repository):
    return repository.register_model("m-1", "isolation_forest", {"a": 1}, "2026-01-01T00:00:00+00:00", 10)


@pytest.fixture
def stored(repository, model_id, make_observation):
    """Six records on two sensors. Steps 1 and 4 are anomalies."""
    observations = [make_observation(i, sensor_id=f"PUMP-0{i % 2 + 1}") for i in range(6)]
    scores = [{"score": 0.1 * i if i in (1, 4) else -0.1, "is_anomaly": i in (1, 4)} for i in range(6)]
    repository.save_scored(observations, scores, model_id)
    return repository


def test_saved_observation_and_prediction_can_be_read_back(repository, model_id, make_observation):
    repository.save_scored([make_observation(pressure=None)], [{"score": 0.25, "is_anomaly": True}], model_id)
    record = repository.find("PUMP-01", START)
    assert record["temperature"] == 45.0
    assert record["pressure"] is None
    assert record["is_anomaly"] is True
    assert record["anomaly_score"] == 0.25
    assert record["model_version"] == "m-1"


def test_find_returns_none_for_an_unknown_record(repository):
    assert repository.find("PUMP-01", START) is None


def test_duplicate_rolls_back_the_whole_batch(stored, model_id, make_observation):
    batch = [make_observation(50), make_observation(0)]
    with pytest.raises(sqlite3.IntegrityError):
        stored.save_scored(batch, [{"score": 0, "is_anomaly": False}] * 2, model_id)
    assert stored.summary()["total_observations"] == 6


def test_foreign_keys_are_enforced(repository, make_observation):
    with pytest.raises(sqlite3.IntegrityError):
        repository.save_scored([make_observation()], [{"score": 0, "is_anomaly": False}], model_id=999)


def test_model_is_registered_once(repository, model_id):
    again = repository.register_model("m-1", "isolation_forest", {}, "2026-01-01T00:00:00+00:00", 10)
    assert again == model_id


def test_records_are_listed_newest_first(stored):
    total, records = stored.list_records()
    times = [record["timestamp"] for record in records]
    assert total == 6
    assert times == sorted(times, reverse=True)


def test_filters_narrow_the_result(stored):
    assert stored.list_records(sensor_id="PUMP-01")[0] == 3
    assert stored.list_records(only_anomalies=True)[0] == 2
    assert stored.list_records(only_anomalies=True, min_score=0.3)[0] == 1
    window = stored.list_records(start=START + timedelta(seconds=20), end=START + timedelta(seconds=40))
    assert window[0] == 3  # both limits are inclusive


def test_paging_reports_the_full_total(stored):
    total, records = stored.list_records(limit=2, offset=4)
    assert total == 6
    assert len(records) == 2


def test_filter_values_are_never_run_as_sql(stored):
    assert stored.list_records(sensor_id="x' OR '1'='1")[0] == 0


def test_time_zones_are_normalized(stored):
    local = START.astimezone(timezone(timedelta(hours=2)))
    assert stored.find("PUMP-01", local) is not None


def test_context_rows_returns_the_preceding_rows_of_one_sensor(stored):
    end = START + timedelta(seconds=40)
    rows = stored.context_rows("PUMP-01", end, end, before=1)
    offsets = sorted((row["timestamp"] - START).total_seconds() for row in rows)
    assert offsets == [20, 40]


def test_summary_counts_everything(stored):
    summary = stored.summary()
    assert summary["total_observations"] == 6
    assert summary["total_anomalies"] == 2
    assert summary["sensor_ids"] == ["PUMP-01", "PUMP-02"]


def test_summary_of_an_empty_database(repository):
    assert repository.summary()["latest_timestamp"] is None

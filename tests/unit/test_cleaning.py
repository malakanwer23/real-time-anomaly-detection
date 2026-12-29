import pandas as pd
import pytest

from app.processing.cleaning import DataValidationError, clean_observations


def test_valid_rows_pass_unchanged(make_observation):
    raw = pd.DataFrame([make_observation(step) for step in range(3)])
    cleaned, report = clean_observations(raw)
    assert len(cleaned) == 3
    assert cleaned["temperature"].tolist() == raw["temperature"].tolist()
    assert report.invalid_rows_removed == report.duplicates_removed == report.missing_values == 0


def test_missing_column_raises(make_observation):
    raw = pd.DataFrame([make_observation()]).drop(columns="pressure")
    with pytest.raises(DataValidationError, match="pressure"):
        clean_observations(raw)


def test_missing_reading_is_kept_and_counted(make_observation):
    cleaned, report = clean_observations(pd.DataFrame([make_observation(voltage=None), make_observation(1)]))
    assert len(cleaned) == 2
    assert report.missing_values == 1


@pytest.mark.parametrize("bad_value", ["broken", 9999.0, -1.0, float("inf")])
def test_unusable_reading_is_blanked(make_observation, bad_value):
    cleaned, report = clean_observations(pd.DataFrame([make_observation(pressure=bad_value)]))
    assert cleaned["pressure"].isna().all()
    assert report.invalid_values_blanked == 1


@pytest.mark.parametrize(
    "changes",
    [
        {"timestamp": "not a date"},
        {"status": "exploded"},
        {"sensor_id": None},
        {"sensor_id": "  "},
        dict.fromkeys(["temperature", "pressure", "voltage", "current", "vibration"]),
    ],
)
def test_unusable_row_is_removed(make_observation, changes):
    cleaned, report = clean_observations(pd.DataFrame([make_observation(), make_observation(1, **changes)]))
    assert len(cleaned) == 1
    assert report.invalid_rows_removed == 1


def test_duplicates_keep_the_first_record(make_observation):
    raw = pd.DataFrame([make_observation(), make_observation(temperature=99.0)])
    cleaned, report = clean_observations(raw)
    assert cleaned["temperature"].tolist() == [45.0]
    assert report.duplicates_removed == 1


def test_same_time_on_two_sensors_is_not_a_duplicate(make_observation):
    raw = pd.DataFrame([make_observation(), make_observation(sensor_id="PUMP-02")])
    assert len(clean_observations(raw)[0]) == 2


def test_rows_are_sorted_by_time(make_observation):
    cleaned, _ = clean_observations(
        pd.DataFrame([make_observation(2), make_observation(0), make_observation(1)])
    )
    assert cleaned["timestamp"].is_monotonic_increasing

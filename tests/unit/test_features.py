import numpy as np
import pandas as pd
import pytest

from app.processing.features import FEATURE_COLUMNS, TelemetryPreprocessor


@pytest.fixture(scope="module")
def preprocessor(dataset):
    return TelemetryPreprocessor().fit(dataset)


def test_output_has_the_expected_shape(preprocessor, dataset):
    features = preprocessor.transform(dataset)
    assert list(features.columns) == FEATURE_COLUMNS
    assert features.index.equals(dataset.index)
    assert np.isfinite(features.to_numpy()).all()


def test_labels_never_influence_features(preprocessor, dataset):
    flipped = dataset.assign(is_anomaly=1 - dataset["is_anomaly"], anomaly_type="x")
    pd.testing.assert_frame_equal(preprocessor.transform(dataset), preprocessor.transform(flipped))
    refitted = TelemetryPreprocessor().fit(flipped)
    pd.testing.assert_frame_equal(refitted.centers_, preprocessor.centers_)


def test_features_do_not_depend_on_the_future(preprocessor, dataset):
    cutoff = 600
    full = preprocessor.transform(dataset).iloc[:cutoff]
    truncated = preprocessor.transform(dataset.iloc[:cutoff])
    pd.testing.assert_frame_equal(full, truncated, atol=1e-9)


def test_live_features_match_offline_features(preprocessor, dataset):
    """The history sent along with a live observation must be long enough."""
    sensor = dataset[dataset["sensor_id"] == "PUMP-01"].reset_index(drop=True)
    assert sensor.isna().any(axis=None)  # gaps are the hard case
    offline = preprocessor.transform(sensor)
    history = preprocessor.history_length
    for position in range(len(sensor)):
        window = sensor.iloc[max(0, position - history) : position + 1]
        live = preprocessor.transform(window).iloc[-1]
        np.testing.assert_allclose(live, offline.iloc[position], atol=1e-9)


def test_same_reading_is_normal_or_unusual_depending_on_status(preprocessor, make_observation):
    running = pd.DataFrame([make_observation()])
    idle = pd.DataFrame([make_observation(status="idle")])
    assert preprocessor.transform(running)["max_abs_dev"].item() < 5
    assert preprocessor.transform(idle)["max_abs_dev"].item() > 20


def test_spike_does_not_linger_in_the_sustained_feature(preprocessor, make_observation):
    rows = [make_observation(step) for step in range(20)]
    rows[10]["voltage"] = 300.0
    features = preprocessor.transform(pd.DataFrame(rows))
    assert features["max_abs_dev"].iloc[10] > 20
    assert features["max_abs_sustained_dev"].max() < 5


def test_frozen_channel_lowers_the_change_feature(preprocessor, make_observation):
    rng = np.random.default_rng(0)
    rows = [
        make_observation(
            step,
            temperature=45 + rng.normal(0, 0.4),
            pressure=4 + rng.normal(0, 0.06),
            voltage=227 + rng.normal(0, 1.2),
            current=8 + rng.normal(0, 0.12),
            vibration=1.8 + rng.normal(0, 0.08),
        )
        for step in range(40)
    ]
    for row in rows[20:]:
        row["pressure"] = 4.0
    change = preprocessor.transform(pd.DataFrame(rows))["min_log_change"]
    assert change.iloc[-1] < change.iloc[19] - 2


def test_missing_reading_uses_the_previous_value(preprocessor, make_observation):
    rows = pd.DataFrame([make_observation(pressure=4.3), make_observation(1, pressure=None)])
    deviations = preprocessor.transform(rows)["pressure_dev"]
    assert deviations.iloc[1] == deviations.iloc[0]


def test_missing_reading_without_history_uses_the_status_median(preprocessor, make_observation):
    features = preprocessor.transform(pd.DataFrame([make_observation(pressure=np.nan)]))
    assert features["pressure_dev"].item() == 0


def test_transform_before_fit_raises(dataset):
    with pytest.raises(RuntimeError, match="fitted"):
        TelemetryPreprocessor().transform(dataset)


def test_fit_requires_every_status(dataset):
    with pytest.raises(ValueError, match="idle"):
        TelemetryPreprocessor().fit(dataset[dataset["status"] != "idle"])


def test_empty_input_gives_empty_output(preprocessor, dataset):
    assert preprocessor.transform(dataset.iloc[:0]).empty

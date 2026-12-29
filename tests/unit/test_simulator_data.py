import numpy as np
import pandas as pd

from simulator.faults import FaultInjector
from simulator.fleet import generate_dataset
from simulator.plant import CURRENT, PRESSURE, PumpUnit
from tests.conftest import START


def test_same_seed_gives_identical_data():
    first, second = generate_dataset(steps=200, seed=5), generate_dataset(steps=200, seed=5)
    pd.testing.assert_frame_equal(first, second)


def test_different_seeds_give_different_data():
    first, second = generate_dataset(steps=200, seed=5), generate_dataset(steps=200, seed=6)
    assert not first["temperature"].equals(second["temperature"])


def test_dataset_contains_every_anomaly_type(raw_dataset):
    assert set(raw_dataset["anomaly_type"]) == {"normal", "point", "contextual", "collective"}
    assert ((raw_dataset["anomaly_type"] != "normal") == (raw_dataset["is_anomaly"] == 1)).all()


def test_current_follows_operating_status(dataset):
    normal = dataset[dataset["is_anomaly"] == 0]
    medians = normal.groupby("status")["current"].median()
    for status, expected in CURRENT.items():
        assert abs(medians[status] - expected) < 0.5


def test_temperature_lags_behind_a_load_change():
    unit = PumpUnit("PUMP-01", np.random.default_rng(0))
    unit.status = "idle"
    unit.temperature = 60.0
    assert unit.step(START)["temperature"] > 50  # still warm just after stopping


def test_idle_contextual_fault_shows_running_current():
    injector = FaultInjector(np.random.default_rng(0))
    observation = {"status": "idle", "current": 0.5, "vibration": 0.3}
    injector._contextual_effect(observation)(observation, 0)
    assert observation["current"] == CURRENT["running"]


def test_running_contextual_fault_shows_idle_pressure():
    injector = FaultInjector(np.random.default_rng(0))
    observation = {"status": "running", "pressure": PRESSURE["running"]}
    injector._contextual_effect(observation)(observation, 0)
    assert observation["pressure"] == PRESSURE["idle"]


def test_collective_faults_last_many_steps(raw_dataset):
    one = raw_dataset.drop_duplicates(["sensor_id", "timestamp"])
    longest = 0
    for _, group in one.groupby("sensor_id"):
        is_collective = group["anomaly_type"] == "collective"
        runs = is_collective.groupby((~is_collective).cumsum()).sum()
        longest = max(longest, runs.max())
    assert longest >= 20

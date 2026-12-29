import json

import numpy as np
import pandas as pd
import pytest

from ml import detectors
from ml.detectors import ALGORITHMS, AnomalyDetector, build_estimator
from ml.evaluation import (
    classification_metrics,
    evaluate,
    false_alarm_origins,
    recall_by_type,
    report_to_markdown,
)
from ml.training import load_split, train_detector


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_training_yields_scores_and_flags(algorithm, dataset, ml_settings):
    detector = train_detector(algorithm, dataset, ml_settings)
    predictions = detector.predict(dataset)
    assert list(predictions.columns) == ["score", "is_anomaly"]
    assert len(predictions) == len(dataset)
    assert np.isfinite(predictions["score"]).all()
    assert (predictions["is_anomaly"] == (predictions["score"] > 0)).all()


def test_contamination_sets_the_flagged_share_of_training_data(detector, dataset, ml_settings):
    assert detector.predict(dataset)["is_anomaly"].mean() == pytest.approx(
        ml_settings.contamination, abs=0.002
    )


def test_training_is_reproducible(detector, dataset, ml_settings):
    again = train_detector("isolation_forest", dataset, ml_settings)
    np.testing.assert_array_equal(again.predict(dataset)["score"], detector.predict(dataset)["score"])


def test_training_ignores_labels(detector, dataset, ml_settings):
    shuffled = dataset.assign(is_anomaly=0, anomaly_type="normal")
    again = train_detector("isolation_forest", shuffled, ml_settings)
    np.testing.assert_array_equal(again.predict(dataset)["score"], detector.predict(dataset)["score"])


def test_obvious_fault_scores_higher_than_normal_reading(detector, make_observation):
    normal = detector.predict(pd.DataFrame([make_observation()]))
    fault = detector.predict(pd.DataFrame([make_observation(status="idle")]))
    assert not normal["is_anomaly"].item()
    assert fault["is_anomaly"].item()
    assert fault["score"].item() > normal["score"].item()


def test_empty_input_gives_empty_predictions(detector, dataset):
    assert detector.predict(dataset.iloc[:0]).empty


def test_unknown_status_is_rejected(detector, make_observation):
    with pytest.raises(KeyError):
        detector.predict(pd.DataFrame([make_observation(status="unknown")]))


def test_save_and_load_preserve_predictions(detector, dataset, tmp_path):
    detector.save(tmp_path)
    loaded = AnomalyDetector.load(tmp_path, "isolation_forest")
    assert loaded.version == detector.version
    pd.testing.assert_frame_equal(loaded.predict(dataset), detector.predict(dataset))


def test_loading_a_missing_model_explains_what_to_do(tmp_path):
    with pytest.raises(FileNotFoundError, match="scripts.bootstrap"):
        AnomalyDetector.load(tmp_path, "lof")


def test_loading_refuses_another_sklearn_version(detector, tmp_path, monkeypatch):
    detector.save(tmp_path)
    monkeypatch.setattr(detectors.sklearn, "__version__", "0.0.1")
    with pytest.raises(RuntimeError, match="0.0.1"):
        AnomalyDetector.load(tmp_path, "isolation_forest")


def test_unknown_algorithm_is_rejected(ml_settings):
    with pytest.raises(ValueError, match="magic"):
        build_estimator("magic", ml_settings)


def test_split_is_chronological(raw_dataset, tmp_path):
    path = tmp_path / "data.csv"
    raw_dataset.to_csv(path, index=False)
    train, evaluation, _ = load_split(path, 0.6)
    assert train["timestamp"].max() < evaluation["timestamp"].min()
    assert len(train) / (len(train) + len(evaluation)) == pytest.approx(0.6, abs=0.01)


def test_metrics_match_a_hand_calculated_example():
    labels = pd.Series([1, 1, 1, 0, 0, 0, 0, 0])
    predictions = pd.DataFrame({"score": [0.9, 0.8, -0.1, 0.5, -0.5, -0.6, -0.7, -0.8]})
    predictions["is_anomaly"] = predictions["score"] > 0
    metrics = classification_metrics(labels, predictions)
    assert metrics["confusion_matrix"] == {"tn": 4, "fp": 1, "fn": 1, "tp": 2}
    assert metrics["precision"] == pytest.approx(2 / 3)
    assert metrics["recall"] == pytest.approx(2 / 3)
    assert metrics["roc_auc"] == pytest.approx(14 / 15)


def test_roc_auc_is_undefined_for_a_single_class():
    predictions = pd.DataFrame({"score": [-0.1, -0.2], "is_anomaly": [False, False]})
    assert classification_metrics(pd.Series([0, 0]), predictions)["roc_auc"] is None


def test_recall_by_type_leaves_out_normal_rows():
    types = pd.Series(["normal", "point", "point"])
    predictions = pd.DataFrame({"is_anomaly": [True, True, False]})
    assert recall_by_type(types, predictions) == {"point": {"rows": 2, "recall": 0.5}}


def test_false_alarms_are_assigned_to_their_origin():
    evaluation = pd.DataFrame(
        {
            "sensor_id": "PUMP-01",
            "status": ["idle"] * 3 + ["running"] * 9,
            "is_anomaly": [0] * 8 + [1] + [0] * 3,
        }
    )
    flagged = [0, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0]  # other, after the change, true alarm, after the fault
    predictions = pd.DataFrame({"is_anomaly": pd.Series(flagged).astype(bool)})
    origins = false_alarm_origins(evaluation, predictions, window=2)
    assert origins == {"after_status_change": 1, "after_fault": 1, "other": 1}


def test_evaluation_report_is_complete_and_serializable(raw_dataset, ml_settings, tmp_path):
    path = tmp_path / "data.csv"
    raw_dataset.to_csv(path, index=False)
    settings = ml_settings.model_copy(update={"sample_data_path": path, "artifacts_dir": tmp_path / "models"})
    train, _, _ = load_split(path, settings.train_fraction)
    for algorithm in ALGORITHMS:
        train_detector(algorithm, train, settings).save(settings.artifacts_dir)
    report = json.loads(json.dumps(evaluate(settings)))
    for algorithm in ALGORITHMS:
        result = report["algorithms"][algorithm]
        assert sum(result["confusion_matrix"].values()) == report["dataset"]["evaluation_rows"]
        assert sum(result["false_alarm_origins"].values()) == result["confusion_matrix"]["fp"]
        assert result["speed"]["single_median_ms"] > 0
    assert "| Isolation Forest |" in report_to_markdown(report)

"""Evaluates the trained detectors on held-out data and records the results."""

import argparse
import json
import platform
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

from app.core.config import PROJECT_ROOT, Settings, get_settings
from ml.detectors import ALGORITHMS, AnomalyDetector
from ml.training import load_split, train_detector

SENSITIVITY_CONTAMINATIONS = (0.01, 0.03, 0.05, 0.10)
MARKDOWN_PATH = PROJECT_ROOT / "docs" / "evaluation_results.md"


def classification_metrics(labels: pd.Series, predictions: pd.DataFrame) -> dict:
    """Compare predictions with the ground truth."""
    truth = labels.astype(bool)
    flagged = predictions["is_anomaly"].astype(bool)
    tn, fp, fn, tp = confusion_matrix(truth, flagged, labels=[False, True]).ravel()
    both_classes = truth.nunique() == 2
    return {
        "precision": float(precision_score(truth, flagged, zero_division=0)),
        "recall": float(recall_score(truth, flagged, zero_division=0)),
        "f1": float(f1_score(truth, flagged, zero_division=0)),
        # ROC-AUC is undefined when only one class is present.
        "roc_auc": float(roc_auc_score(truth, predictions["score"])) if both_classes else None,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def recall_by_type(types: pd.Series, predictions: pd.DataFrame) -> dict[str, dict]:
    """Return how many rows of each anomaly type were flagged."""
    result = {}
    for name, flagged in predictions["is_anomaly"].groupby(types):
        if name != "normal":
            result[str(name)] = {"rows": int(len(flagged)), "recall": float(flagged.mean())}
    return result


def false_alarm_origins(evaluation: pd.DataFrame, predictions: pd.DataFrame, window: int) -> dict[str, int]:
    """Count false alarms that fall within `window` steps after a possible cause."""
    grouped = evaluation.groupby("sensor_id")
    previous_status = grouped["status"].shift()
    changed = (evaluation["status"] != previous_status) & previous_status.notna()
    recent_change, recent_fault = (
        flag.astype(int)
        .groupby(evaluation["sensor_id"])
        .transform(lambda values: values.rolling(window + 1, min_periods=1).max())
        .astype(bool)
        for flag in (changed, evaluation["is_anomaly"].astype(bool))
    )
    false_alarm = predictions["is_anomaly"] & (evaluation["is_anomaly"] == 0)
    return {
        "after_status_change": int((false_alarm & recent_change).sum()),
        "after_fault": int((false_alarm & recent_fault & ~recent_change).sum()),
        "other": int((false_alarm & ~recent_change & ~recent_fault).sum()),
    }


def measure_speed(
    detector: AnomalyDetector, frame: pd.DataFrame, singles: int = 200, repeats: int = 5
) -> dict:
    """Time feature building plus scoring, for one row at a time and in bulk."""
    sensor = frame[frame["sensor_id"] == frame["sensor_id"].iloc[0]].reset_index(drop=True)
    history = detector.preprocessor.history_length
    singles = min(singles, len(sensor) - history)
    if singles < 1:
        raise ValueError("Not enough rows per sensor to measure single-observation speed")

    detector.predict(sensor.iloc[: history + 1])  # warm-up, not timed
    latencies = []
    for start in range(singles):
        window = sensor.iloc[start : start + history + 1]
        began = time.perf_counter()
        detector.predict(window)
        latencies.append((time.perf_counter() - began) * 1000)

    durations = []
    for _ in range(repeats):
        began = time.perf_counter()
        detector.predict(frame)
        durations.append(time.perf_counter() - began)

    return {
        "single_median_ms": float(np.median(latencies)),
        "single_p95_ms": float(np.percentile(latencies, 95)),
        "single_per_second": float(1000 / np.mean(latencies)),
        "batch_rows": int(len(frame)),
        "batch_per_second": float(len(frame) / np.median(durations)),
    }


def contamination_sensitivity(
    train: pd.DataFrame, evaluation: pd.DataFrame, settings: Settings
) -> list[dict]:
    """Retrain with several contamination values to show the trade-off.

    This table describes behaviour. It is not used to pick the setting, because
    that would tune the model on the evaluation data.
    """
    rows = []
    for algorithm in ALGORITHMS:
        for value in SENSITIVITY_CONTAMINATIONS:
            detector = train_detector(algorithm, train, settings.model_copy(update={"contamination": value}))
            metrics = classification_metrics(evaluation["is_anomaly"], detector.predict(evaluation))
            rows.append(
                {
                    "algorithm": algorithm,
                    "contamination": value,
                    **{key: metrics[key] for key in ("precision", "recall", "f1")},
                }
            )
    return rows


def evaluate(settings: Settings) -> dict:
    """Evaluate every saved detector and return the full report."""
    train, evaluation, cleaning = load_split(settings.sample_data_path, settings.train_fraction)
    results = {}
    for algorithm in ALGORITHMS:
        detector = AnomalyDetector.load(settings.artifacts_dir, algorithm)
        predictions = detector.predict(evaluation)
        results[algorithm] = {
            "version": detector.version,
            "parameters": detector.parameters,
            **classification_metrics(evaluation["is_anomaly"], predictions),
            "recall_by_type": recall_by_type(evaluation["anomaly_type"], predictions),
            "false_alarm_origins": false_alarm_origins(evaluation, predictions, settings.rolling_window),
            "speed": measure_speed(detector, evaluation),
        }
    return {
        "evaluated_at": datetime.now(UTC).isoformat(),
        "active_model": settings.active_model,
        "environment": {
            "python": platform.python_version(),
            "machine": platform.machine(),
            "system": platform.system(),
        },
        "dataset": {
            "training_rows": len(train),
            "evaluation_rows": len(evaluation),
            "evaluation_anomaly_rate": float(evaluation["is_anomaly"].mean()),
            "cleaning": cleaning.to_dict(),
        },
        "algorithms": results,
        "contamination_sensitivity": contamination_sensitivity(train, evaluation, settings),
    }


def report_to_markdown(report: dict) -> str:
    """Render the report as the Markdown page kept in docs/."""
    data = report["dataset"]
    names = {"isolation_forest": "Isolation Forest", "lof": "Local Outlier Factor"}
    lines = [
        "# Evaluation results",
        "",
        "Generated by `python -m ml.evaluation --write-docs`. Do not edit by hand.",
        "",
        f"- Run at: {report['evaluated_at']}",
        f"- Python {report['environment']['python']} on {report['environment']['system']} "
        f"{report['environment']['machine']}",
        f"- Training rows: {data['training_rows']}",
        f"- Evaluation rows: {data['evaluation_rows']}, of which "
        f"{data['evaluation_anomaly_rate']:.2%} are labelled anomalous",
        "",
        "## Detection quality",
        "",
        "| Algorithm | Precision | Recall | F1 | ROC-AUC | TP | FP | FN | TN |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for key, result in report["algorithms"].items():
        cm = result["confusion_matrix"]
        auc = "n/a" if result["roc_auc"] is None else f"{result['roc_auc']:.3f}"
        lines.append(
            f"| {names[key]} | {result['precision']:.3f} | {result['recall']:.3f} | {result['f1']:.3f} "
            f"| {auc} | {cm['tp']} | {cm['fp']} | {cm['fn']} | {cm['tn']} |"
        )
    lines += [
        "",
        "## Recall by anomaly type",
        "",
        "| Type | Rows | Isolation Forest | Local Outlier Factor |",
        "|---|---|---|---|",
    ]
    forest, lof = (report["algorithms"][key]["recall_by_type"] for key in ALGORITHMS)
    for name, entry in forest.items():
        lines.append(f"| {name} | {entry['rows']} | {entry['recall']:.3f} | {lof[name]['recall']:.3f} |")
    lines += [
        "",
        "## Origin of false alarms",
        "",
        "Counted within one rolling window after a status change or a real fault.",
        "",
        "| Algorithm | After a status change | After a fault | Other |",
        "|---|---|---|---|",
    ]
    for key, result in report["algorithms"].items():
        origins = result["false_alarm_origins"]
        lines.append(
            f"| {names[key]} | {origins['after_status_change']} "
            f"| {origins['after_fault']} | {origins['other']} |"
        )
    lines += [
        "",
        "## Speed (feature building plus scoring, no HTTP or database)",
        "",
        "| Algorithm | Median per observation | 95th percentile | One at a time | In bulk |",
        "|---|---|---|---|---|",
    ]
    for key, result in report["algorithms"].items():
        speed = result["speed"]
        lines.append(
            f"| {names[key]} | {speed['single_median_ms']:.1f} ms | {speed['single_p95_ms']:.1f} ms "
            f"| {speed['single_per_second']:.0f} obs/s | {speed['batch_per_second']:,.0f} obs/s |"
        )
    lines += [
        "",
        "## Contamination sensitivity",
        "",
        "Each row is a model retrained on the same training period.",
        "",
        "| Algorithm | Contamination | Precision | Recall | F1 |",
        "|---|---|---|---|---|",
    ]
    for row in report["contamination_sensitivity"]:
        lines.append(
            f"| {names[row['algorithm']]} | {row['contamination']:.2f} | {row['precision']:.3f} "
            f"| {row['recall']:.3f} | {row['f1']:.3f} |"
        )
    return "\n".join(lines) + "\n"


def write_report(report: dict, path: Path) -> None:
    """Save the report as JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")


def main() -> None:
    """Evaluate the saved models and write the report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-docs", action="store_true", help=f"also update {MARKDOWN_PATH.name}")
    args = parser.parse_args()

    settings = get_settings()
    report = evaluate(settings)
    write_report(report, settings.evaluation_report_path)
    markdown = report_to_markdown(report)
    print(markdown)
    if args.write_docs:
        MARKDOWN_PATH.write_text(markdown, encoding="utf-8")


if __name__ == "__main__":
    main()

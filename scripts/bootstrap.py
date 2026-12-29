"""One command to prepare a fresh clone: data (if missing), models, evaluation."""

from app.core.config import get_settings
from ml import evaluation, training
from scripts.generate_data import write_dataset


def main() -> None:
    """Create everything the API needs before it can serve predictions."""
    settings = get_settings()
    if settings.sample_data_path.exists():
        print(f"Using existing dataset {settings.sample_data_path}")
    else:
        write_dataset(settings.sample_data_path, 5000, settings.stream_sensor_count, settings.random_seed)
    training.main()
    report = evaluation.evaluate(settings)
    evaluation.write_report(report, settings.evaluation_report_path)
    print(evaluation.report_to_markdown(report))


if __name__ == "__main__":
    main()

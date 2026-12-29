"""Command line: write a synthetic telemetry dataset to CSV."""

import argparse
from pathlib import Path

from app.core.config import get_settings
from simulator.fleet import generate_dataset


def write_dataset(path: Path, steps: int, sensors: int, seed: int) -> None:
    """Generate a dataset, save it and print a short summary."""
    frame = generate_dataset(steps=steps, sensor_count=sensors, seed=seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    print(f"Wrote {len(frame)} rows to {path}")
    print(frame["anomaly_type"].value_counts().to_string())


def main() -> None:
    """Parse arguments and write the dataset."""
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=settings.sample_data_path)
    parser.add_argument("--steps", type=int, default=5000, help="sampling steps per sensor")
    parser.add_argument("--sensors", type=int, default=settings.stream_sensor_count)
    parser.add_argument("--seed", type=int, default=settings.random_seed)
    args = parser.parse_args()
    write_dataset(args.output, args.steps, args.sensors, args.seed)


if __name__ == "__main__":
    main()

"""Reads the evaluation report written by `ml.evaluation`."""

import json
from pathlib import Path

from app.core.errors import ReportUnavailableError


def load_evaluation_report(path: Path) -> dict:
    """Return the report, or raise `ReportUnavailableError` if it is unusable."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ReportUnavailableError("No evaluation report. Run: python -m scripts.bootstrap") from error
    except json.JSONDecodeError as error:
        raise ReportUnavailableError(f"The evaluation report at {path.name} is not valid JSON") from error

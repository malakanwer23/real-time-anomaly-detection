"""Domain errors. The API layer maps each one to an HTTP status code."""


class ModelUnavailableError(Exception):
    """No trained model could be loaded."""


class ReportUnavailableError(Exception):
    """The evaluation report has not been generated yet."""


class StreamStateError(Exception):
    """The simulator cannot perform the action in its current state."""

"""Execution exceptions that preserve the job ID and available receipt."""


class AlgorithmExecutionError(RuntimeError):
    """A task group could not provide the requested measurements."""

    def __init__(self, message: str, record: dict):
        self.detail = message
        self.job_id = record["job_id"]
        self.record = record
        super().__init__(f"{self.job_id}: {message}")


class VQEExecutionError(AlgorithmExecutionError):
    """A submitted task group could not provide the requested VQE measurements."""

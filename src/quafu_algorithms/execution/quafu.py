"""Translate requests and receipts for the QUAFU SDK cloud path."""

from collections.abc import Mapping

from ..exceptions import AlgorithmExecutionError
from ..records import new_record


def _sdk():
    try:
        import quafu
    except ModuleNotFoundError as error:
        if error.name != "quafu":
            raise
        raise ImportError("Install quafu-algorithms[baihua] to use QUAFU backends") from error
    if not callable(getattr(quafu, "submit", None)) or not callable(getattr(quafu, "job", None)):
        raise ImportError("The imported quafu module does not provide the quafu-sdk submit/job API")
    return quafu


def _measurement(result):
    return {
        "task_id": result.task_id,
        "sequence": result.seq,
        "name": result.name,
        "status": result.status,
        "backend": result.backend,
        "bit_order": result.bit_order,
        "n_clbits": result.n_clbits,
        "shots_requested": result.shots_requested,
        "shots_returned": result.shots_returned,
        "counts": result.counts,
        "measurements": result.measurements,
        "calibration_id": result.calibration_id,
        "error": result.error,
    }


def _receipt_object(value, field):
    # Older receipts can omit optional metadata. An explicitly malformed field is an error.
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"invalid receipt object: {field}")
    return value


def collect_measurements(requests, *, backend, shots, timeout, name, job_id=None):
    """Submit a batch or collect an existing job, returning its receipt and QASM.

    Keep original submitted QASM for the separate receipt validation step.
    """

    sdk = _sdk()
    submit_new = job_id is None
    if submit_new:
        inputs = [{"qasm": request.qasm, "name": request.name} for request in requests]
        job = sdk.submit(inputs, target=backend, shots=shots, compiler="qiskit", name=name)
        job_id = job.id

    record = new_record(job_id, backend, sdk.__version__, shots)
    if not submit_new:
        try:
            job = sdk.job(job_id)
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise AlgorithmExecutionError(f"invalid task group lookup: {error}", record) from error

    submitted_qasms = []
    try:
        results = job.results(timeout=timeout)
        for index, result in enumerate(results):
            record["groups"].append(_measurement(result))
            row = _receipt_object(getattr(result, "raw", None), "task")
            timeline = _receipt_object(row.get("timeline"), "timeline")
            created = timeline.get("created_at")
            if index == 0 and isinstance(created, str):
                record["date"] = created[:10]
                record["submitted_at"] = created
            circuit = _receipt_object(row.get("circuit"), "circuit")
            submitted = _receipt_object(circuit.get("submitted"), "circuit.submitted")
            submitted_qasms.append(submitted.get("text"))
    except sdk.Timeout:
        # Keep the SDK exception and its job ID available for a later lookup.
        raise
    except sdk.QuafuError as error:
        raise AlgorithmExecutionError("could not retrieve the task group's measurements", record) from error
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise AlgorithmExecutionError(f"invalid task group receipt: {error}", record) from error
    return record, submitted_qasms

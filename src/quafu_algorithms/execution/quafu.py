"""Translate requests and receipts for the QUAFU SDK cloud path."""

import re
from collections.abc import Mapping

from qiskit import qasm2

from ..exceptions import AlgorithmExecutionError
from ..records import new_record


def _sdk():
    try:
        import quafu
    except ModuleNotFoundError as error:
        if error.name != "quafu":
            raise
        raise ImportError("Install quafu-algorithms[quafu] to use QUAFU backends") from error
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


def _validate_identity(row, job_id, backend, returned):
    """Cross-check explicit fields before relying on the SDK's derived backend."""
    job = _receipt_object(row.get("job"), "job")
    if job.get("job_id") not in (None, job_id):
        raise ValueError("job_id does not match the requested group")
    if row.get("target") not in (None, backend):
        raise ValueError("target does not match the requested backend")

    # The SDK exposes the target as backend for simulators. Check the
    # dispatcher chip separately when a simulator models a specific device.
    if backend == "sim":
        kind, chip = "sim", ""
    elif backend.endswith("-sim-jiuding"):
        kind, chip = "sim", backend.removesuffix("-sim-jiuding")
    elif backend.endswith("-sim"):
        kind, chip = "noisy", backend.removesuffix("-sim")
    else:
        kind, chip = "real", backend
    if row.get("kind") not in (None, kind):
        raise ValueError(f"kind does not match {backend} (expected {kind})")
    if row.get("chip") not in (None, chip):
        raise ValueError("chip does not match the requested device")
    # Finished tasks may have a placeholder error object with null fields.
    if _receipt_object(row.get("error"), "error").get("category") is not None:
        raise ValueError("Finished task reports an error category")
    # The SDK prefers result.shots_returned when both sections report a total.
    total = _receipt_object(row.get("execution"), "execution").get("shots_returned")
    if total is not None and (type(total) is not int or total != returned):
        raise ValueError("execution.shots_returned conflicts with result counts")


def _executed_readout(executed):
    """Return measured classical bits and any identifiable physical wires."""
    text = executed.get("text")
    if text is None or executed.get("executed_source") == "assumed_passthrough":
        return None
    if not isinstance(text, str):
        raise ValueError("invalid circuit.executed.text")
    # Native gates can exceed qelib1. Parse only register and final measurement
    # statements, omitting the header comments that describe the initial layout.
    text = re.sub(r'//[^\r\n]*|"[^"]*"', " ", text)
    statements = re.findall(r"\b(?:qreg|creg|measure)\s+[^;{}]*;", text)
    if not statements:
        return None
    try:
        circuit = qasm2.loads("OPENQASM 2.0;\n" + "\n".join(statements), include_path=())
    except qasm2.QASM2ParseError:
        return None
    # With multiple quantum registers a flattened wire index may not be a
    # device ID. The classical destinations are still known.
    physical_ids = len(circuit.qregs) == 1
    measured = {}
    for step in circuit.data:
        bit = circuit.find_bit(step.clbits[0]).index
        if bit in measured:
            raise ValueError("executed readout repeats a classical bit")
        measured[bit] = circuit.find_bit(step.qubits[0]).index if physical_ids else None
    # An explicit program with zero readouts differs from a missing program.
    return measured


def _validate_placement(circuit, measurements):
    """Compare final, not initial, wire assignments after routing."""
    executed = _receipt_object(circuit.get("executed"), "circuit.executed")
    wires = _executed_readout(executed)
    final = _receipt_object(circuit.get("layout"), "circuit.layout").get("final")
    if wires is None and final is None:
        return
    if wires is not None and wires.keys() != {item["cbit"] for item in measurements}:
        raise ValueError("executed readout and receipt measure different classical bits")
    used = set()
    for item in measurements:
        # A legacy measurement may omit its physical ID. Still compare the
        # routed logical wire with the readout of the corresponding cbit.
        physical = item.get("physical_qubit")
        wire = wires[item["cbit"]] if wires is not None else None
        if wire is not None:
            if physical is not None and physical != wire:
                raise ValueError("physical_qubit conflicts with the executed readout")
            physical = wire
        if final is not None:
            logical = item["virtual_qubit"]
            if (not isinstance(final, list) or not 0 <= logical < len(final)
                    or type(final[logical]) is not int or final[logical] < 0
                    or (physical is not None and final[logical] != physical)):
                raise ValueError("physical_qubit conflicts with the final layout")
            physical = final[logical]
        if physical is None:
            continue
        if physical in used:
            raise ValueError("Repeated physical_qubit in final measurements")
        used.add(physical)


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
    submitted_qasms = []
    try:
        # job() already queries /status. Preserve the known ID even when
        # that first request fails before we have a handle to read results.
        if not submit_new:
            job = sdk.job(job_id)
        results = list(job.results(timeout=timeout))
        # Retain every decoded circuit, including later ones if validation fails.
        record["groups"].extend(_measurement(result) for result in results)
        for index, result in enumerate(results):
            row = _receipt_object(getattr(result, "raw", None), "task")
            timeline = _receipt_object(row.get("timeline"), "timeline")
            created = timeline.get("created_at")
            if index == 0 and isinstance(created, str):
                record["date"] = created[:10]
                record["submitted_at"] = created
            circuit = _receipt_object(row.get("circuit"), "circuit")
            if result.status == "Finished":
                try:
                    _validate_identity(row, job_id, backend, result.shots_returned)
                    _validate_placement(circuit, result.measurements)
                except ValueError as error:
                    raise ValueError(f"{result.task_id}: {error}") from error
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

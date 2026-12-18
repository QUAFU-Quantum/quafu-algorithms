"""Validate finite-sampling receipts against the ordered circuit plan."""

from collections.abc import Mapping, Sequence
from numbers import Integral

from ..adapters.qiskit.circuits import submitted_circuit_matches
from ..exceptions import AlgorithmExecutionError
from .quafu import collect_measurements


def _is_index(value):
    return isinstance(value, Integral) and not isinstance(value, bool) and value >= 0


def normalize_measurements(raw_measurements, expected_measurements, n_clbits):
    """Return validated logical, physical and classical mappings, ordered by cbit."""
    if not isinstance(raw_measurements, Sequence) or isinstance(raw_measurements, (str, bytes)):
        raise ValueError("Invalid measurement list")
    rows = {}
    logical_qubits = set()
    physical_qubits = set()
    for measurement in raw_measurements:
        if not isinstance(measurement, Mapping):
            raise ValueError("Invalid measurement row")
        logical = measurement.get("virtual_qubit")
        classical = measurement.get("cbit")
        physical = measurement.get("physical_qubit")
        if not _is_index(logical) or not _is_index(classical) or classical >= n_clbits:
            raise ValueError("Invalid logical qubit or classical bit")
        if logical in logical_qubits or classical in rows:
            raise ValueError("Repeated logical qubit or classical bit")
        # Some receipts omit the device placement entirely or for individual bits.
        if physical is not None:
            if not _is_index(physical):
                raise ValueError("Invalid physical qubit")
            if physical in physical_qubits:
                raise ValueError("Repeated physical qubit")
            physical_qubits.add(physical)
        logical_qubits.add(logical)
        rows[classical] = {
            "logical_qubit": logical,
            "physical_qubit": physical,
            "cbit": classical,
        }
    if {row["logical_qubit"]: bit for bit, row in rows.items()} != expected_measurements:
        raise ValueError("Unexpected logical measurement mapping")
    return [rows[bit] for bit in sorted(rows)]


def counted_shots(counts, n_clbits, shots_returned, bit_order):
    """Check fixed-width counts and use the number actually measured."""
    if bit_order != "c0_rightmost":
        raise ValueError("Unknown bit order")
    if not isinstance(counts, Mapping) or not counts or any(
        not isinstance(bits, str) or len(bits) != n_clbits or set(bits) - {"0", "1"}
        or not _is_index(count)
        for bits, count in counts.items()
    ):
        raise ValueError("Invalid measurement counts")
    total = sum(counts.values())
    # Downstream estimates use the receipt's actual shot total as their denominator.
    if total <= 0 or not _is_index(shots_returned) or total != shots_returned:
        raise ValueError("Counts do not match actual shots")
    return total


def sample_quafu(requests, *, backend, shots, timeout, name, job_id=None):
    """Collect and validate each cloud result against its submitted request."""

    record, submitted_qasms = collect_measurements(
        requests, backend=backend, shots=shots, timeout=timeout, name=name, job_id=job_id,
    )
    groups = record["groups"]
    if len(groups) != len(requests):
        raise AlgorithmExecutionError(f"expected {len(requests)} measurement results, received {len(groups)}", record)
    if len(submitted_qasms) != len(groups):
        raise AlgorithmExecutionError("receipt metadata does not match the number of measurement results", record)

    for index, (request, group, submitted) in enumerate(zip(requests, groups, submitted_qasms)):
        task_id = group["task_id"]
        # The SDK identifies each circuit as <job ID>-<sequence>, even on recovery.
        if task_id != f"{record['job_id']}-{index}":
            raise AlgorithmExecutionError(f"task ID does not belong to measurement {index} in this group", record)
        if not _is_index(group["sequence"]) or group["sequence"] != index or group["name"] not in (None, request.name):
            raise AlgorithmExecutionError(f"circuit order or name does not match measurement {index}", record)
        if group["status"] != "Finished" or group["backend"] != backend:
            raise AlgorithmExecutionError(f"{task_id} did not finish on {backend}", record)
        if group["counts"] is None:
            raise AlgorithmExecutionError(f"{task_id} has no measurement counts", record)

        try:
            width = group["n_clbits"]
            if not _is_index(width) or width != request.n_clbits:
                raise ValueError("Unexpected classical bit width")
            normalize_measurements(group["measurements"], request.expected_measurements, width)
        except ValueError as error:
            raise AlgorithmExecutionError(f"{task_id} has an invalid measurement mapping: {error}", record) from error
        requested_shots = group["shots_requested"]
        if requested_shots is not None and (not _is_index(requested_shots) or requested_shots == 0):
            raise AlgorithmExecutionError(f"{task_id} has an invalid number of requested shots", record)
        if shots is not None and requested_shots != shots:
            raise AlgorithmExecutionError(f"{task_id} has an unexpected number of requested shots", record)

        # Fresh receipts can omit the original program. Recovery always requires it.
        if (job_id is not None or submitted is not None) and not submitted_circuit_matches(submitted, request.qasm):
            raise AlgorithmExecutionError(f"{task_id} submitted QASM does not match the requested circuit", record)
        try:
            actual_shots = counted_shots(group["counts"], width, group["shots_returned"], group["bit_order"])
        except ValueError as error:
            raise AlgorithmExecutionError(f"{task_id}: {error}", record) from error
        if requested_shots is not None and actual_shots > requested_shots:
            raise AlgorithmExecutionError(f"{task_id} returned more shots than requested", record)

    requested = {group["shots_requested"] for group in groups}
    if shots is None and len(requested) == 1:
        record["shots_per_group_requested"] = next(iter(requested))
    return record

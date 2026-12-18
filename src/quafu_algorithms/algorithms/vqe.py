"""Public VQE interface for local variational fitting and fixed-angle Baihua evaluation.

This layer validates the requested run and dispatches to the Qiskit
implementation.
"""

from collections.abc import Mapping, Sequence
from math import isfinite
from numbers import Integral, Real
from typing import Optional

from qiskit import QuantumCircuit

from ..implementations.qiskit.vqe import evaluate_baihua, evaluate_local, prepare
from ..results import VQEResult


def _validate_timeout(timeout):
    if timeout is not None and (
        isinstance(timeout, bool) or not isinstance(timeout, Real) or not isfinite(timeout) or timeout < 0
    ):
        raise ValueError("timeout must be None or a finite nonnegative number of seconds")


def vqe(
    hamiltonian: Mapping[str, float],
    ansatz: QuantumCircuit,
    *,
    initial: Optional[Sequence[float]] = None,
    optimizer: str = "cobyla",
    backend: str = "simulator",
    shots: int = 8192,
    max_rounds: int = 200,
    timeout: Optional[float] = None,
) -> VQEResult:
    """Find or evaluate the energy of a parameterized quantum state.

    hamiltonian maps equal-width Pauli labels to finite real coefficients.
    The rightmost label is qubit zero. ansatz is a Qiskit state-preparation
    circuit of that width, with no measurement or reset in its operations
    or their definitions. initial follows tuple(ansatz.parameters) and
    supplies one angle per parameter.

    The simulator uses exact expectations. A positive max_rounds sets the
    local COBYLA evaluation budget, with zero initial angles by default.
    max_rounds=0 evaluates a fixed state on either backend, so a circuit
    with unbound parameters requires initial. A QUAFU login is required to
    measure on Baihua. shots gives the request per measurement group, and
    the energy estimate uses each group's raw counts and actual shot total.
    Baihua measurement circuits containing Delay raise ValueError before
    submission because OpenQASM 2 export drops the time unit.

    The result returns the energy in the Hamiltonian's units, the angles
    and bound circuit, status information, and a receipt for the cloud job.
    """
    if backend not in ("simulator", "Baihua"):
        raise ValueError("backend must be 'simulator' or 'Baihua'")
    if optimizer != "cobyla":
        raise ValueError("optimizer must be 'cobyla' in this version")
    if isinstance(max_rounds, bool) or not isinstance(max_rounds, Integral) or max_rounds < 0:
        raise ValueError("max_rounds must be a nonnegative integer")
    if backend == "Baihua":
        if max_rounds != 0:
            raise ValueError("Baihua supports fixed-parameter evaluation only (max_rounds=0)")
        if isinstance(shots, bool) or not isinstance(shots, Integral) or shots <= 0:
            raise ValueError("shots must be a positive integer for Baihua")
        _validate_timeout(timeout)

    groups, theta = prepare(hamiltonian, ansatz, initial, fixed=max_rounds == 0)
    if backend == "Baihua":
        bound = ansatz.assign_parameters(theta)
        return evaluate_baihua(hamiltonian, bound, theta, groups, shots=int(shots), timeout=timeout)
    return evaluate_local(hamiltonian, ansatz, theta, groups, max_rounds=max_rounds)


def _collect_baihua_energy(
    hamiltonian: Mapping[str, float],
    ansatz: QuantumCircuit,
    *,
    job_id: str,
    initial: Optional[Sequence[float]] = None,
    timeout: Optional[float] = None,
) -> VQEResult:
    """Validate and reduce the original VQE measurement groups for the LiH CLI.

    The shared sampler reads the existing job through the QUAFU SDK.
    The original Hamiltonian, ansatz and angles identify the expected
    circuits and determine the energy reduction.
    """
    if not isinstance(job_id, str) or not job_id.strip():
        raise ValueError("Provide an existing Baihua job_id")
    _validate_timeout(timeout)
    groups, theta = prepare(hamiltonian, ansatz, initial, fixed=True)
    if not groups:
        raise ValueError("This Hamiltonian has no measurement groups to recover")
    bound = ansatz.assign_parameters(theta)
    return evaluate_baihua(hamiltonian, bound, theta, groups, shots=None, timeout=timeout, job_id=job_id.strip())

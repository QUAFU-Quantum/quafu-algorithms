"""Public QAOA entry point for binary quadratic optimization.

Validate a QUBO and the selected mixer, then return exact local expectations
or estimates from a fixed-angle cloud measurement, together with candidates.
"""

from dataclasses import dataclass, field
from math import isfinite
from numbers import Integral, Real
from typing import Optional

import numpy as np
from qiskit import QuantumCircuit
from scipy.optimize import minimize

from ..exceptions import AlgorithmExecutionError
from ..execution.backends import run_counts, validate_backend
from ..execution.local import exact_probabilities
from ..implementations.qiskit.qaoa import (
    circuit_for_angles, energy_vector, ising_terms, lower_tail_mean, mean_energy,
    sampled_energies, validate_cloud_energies,
)
from ..problems import QUBOProblem, _ordered_values


@dataclass(frozen=True)
class QAOAResult:
    """Angles, estimates, samples, and the best feasible sampled assignment.

    Assignment tuples are in variable order. Count strings use c0 on the
    right. Cloud execution attaches a task record. Local fixed-angle runs
    keep exact probabilities for the probability() lookup.
    """

    theta: tuple[float, ...]
    value: float
    cvar: float
    counts: dict
    best_solution: Optional[tuple[int, ...]]
    best_value: Optional[float]
    feasible_rate: float
    circuit: QuantumCircuit
    evaluations: int
    converged: Optional[bool]
    record: Optional[dict]
    _probabilities: Optional[np.ndarray] = field(repr=False, compare=False)

    @property
    def n_qubits(self):
        return self.circuit.num_qubits

    @property
    def layers(self):
        return len(self.theta) // 2

    @property
    def n_two_qubit_gates(self):
        return sum(item.operation.num_qubits == 2 for item in self.circuit.data)

    def probability(self, values):
        """Return an ideal probability. Input values follow variable order x[0], x[1], …."""
        if self._probabilities is None:
            raise ValueError("An exact probability is available only on the local simulator")
        bits = _ordered_values(values)
        if len(bits) != self.n_qubits or any(bit not in (0, 1) for bit in bits):
            raise ValueError("Provide one binary value per variable")
        return float(self._probabilities[sum(int(bit) << i for i, bit in enumerate(bits))])


def _qubo_problem(problem):
    if isinstance(problem, QUBOProblem):
        return problem
    if getattr(problem, "type", None) != "qubo":
        raise ValueError("problem must be QUBOProblem or a QUAFU SDK QUBO Problem")
    return QUBOProblem(problem.num_variables, problem.quadratic, problem.linear, problem.offset)


def _probability_value(value, name, *, zero):
    if isinstance(value, bool) or not isinstance(value, Real) or not zero < value <= 1 or not float(value) > zero:
        raise ValueError(f"{name} must be greater than {zero} and at most 1")
    return float(value)


def _count_metrics(problem, counts, fraction, cardinality):
    keys = sorted(bits for bits, count in counts.items() if count)
    # The result exposes variable order, while the integer masks use c0-rightmost keys.
    solutions = [tuple(int(bit) for bit in reversed(key)) for key in keys]
    exact, energies = sampled_energies(problem, keys)
    shots = [int(counts[key]) for key in keys]
    total = sum(shots)
    weights = np.array(shots, dtype=float) / total
    # Use all returned shots for the mean and CVaR. Feasibility limits the best-solution search.
    feasible = [i for i, bits in enumerate(solutions) if cardinality is None or sum(bits) == cardinality]
    # Divide once so an all-feasible histogram always reports exactly one.
    feasible_rate = sum(shots[i] for i in feasible) / total
    # A large offset can make distinct sample energies round to the same float.
    best = min(feasible, key=exact.__getitem__) if feasible else None
    mean = mean_energy(problem, energies, weights, counts=counts)
    tail = mean if fraction == 1 else lower_tail_mean(energies, weights, fraction)
    return mean, tail, solutions[best] if best is not None else None, (
        float(energies[best]) if best is not None else None
    ), feasible_rate


def qaoa(
    problem, layers=1, initial=None, optimizer="cobyla", backend="simulator", shots=8192,
    max_rounds=200, wait=True, *, cvar_fraction=1.0, cardinality=None, feasible_initial=None,
    warm_start=None, cost_scale=None, seed=None, timeout=None,
):
    """Optimize a QUBO locally or evaluate fixed angles on a QUAFU target.

    problem is a package QUBOProblem or a QUAFU SDK QUBO Problem. initial
    contains one gamma and beta per layer, with all gammas before all betas.
    Use max_rounds=0 with explicit initial angles for a single evaluation.
    A cloud target submits a new task; set timeout to bound result waiting.

    cardinality=k selects an XY mixer starting at a feasible k-one string.
    warm_start supplies one relaxed probability per variable for a different
    mixer. Probabilities are clipped to [0.05, 0.95] before preparation.
    cvar_fraction sets the low-energy mass included in the objective.

    Local value and cvar use ideal probabilities. With the XY mixer only
    strings with k ones have nonzero ideal probability. Cloud estimates use
    every returned shot, including infeasible outcomes. In both modes the
    best solution and feasible_rate describe finite samples. seed controls
    the local sampler. A cloud scoring error retains the job ID and the
    available measurements in AlgorithmExecutionError.
    """
    validate_backend(backend)
    problem = _qubo_problem(problem)
    width = problem.num_variables
    if isinstance(layers, bool) or not isinstance(layers, Integral) or layers < 1:
        raise ValueError("layers must be a positive integer")
    # Narrow NumPy scalars can wrap in both the budget and angle-count checks.
    layers = int(layers)
    if isinstance(max_rounds, bool) or not isinstance(max_rounds, Integral) or max_rounds < 0:
        raise ValueError("max_rounds must be a nonnegative integer")
    if isinstance(shots, bool) or not isinstance(shots, Integral) or shots <= 0:
        raise ValueError("shots must be a positive integer")
    if optimizer != "cobyla" or wait is not True:
        raise ValueError("This version uses COBYLA and waits for the result")
    if backend != "simulator" and max_rounds != 0:
        raise ValueError("Cloud QAOA requires fixed angles (max_rounds=0)")
    max_width = 16 if max_rounds else 24
    if backend == "simulator" and width > max_width:
        raise ValueError(f"Local QAOA for this mode supports at most {max_width} qubits")
    if max_rounds and max_rounds < 2 * layers + 2:
        raise ValueError("COBYLA requires at least 2 * layers + 2 evaluations")
    if initial is None and max_rounds == 0:
        raise ValueError("Provide initial angles for fixed-angle execution")
    if np.ma.is_masked(initial):
        raise ValueError("initial must not contain masked angles")
    angles = np.asarray([0.2] * layers + [0.4] * layers if initial is None else initial)
    if angles.shape != (2 * layers,) or angles.dtype.kind not in "iuf" or not np.isfinite(angles).all():
        raise ValueError("Provide one finite gamma and beta per layer")
    # NumPy integer angles otherwise retain their narrow dtype in phase arithmetic.
    with np.errstate(over="ignore"):
        angles = angles.astype(float, copy=False)
    if not np.isfinite(angles).all():
        raise ValueError("QAOA angles must be representable as finite floats")
    fraction = _probability_value(cvar_fraction, "cvar_fraction", zero=0.0)
    feasible_bits = warm_angles = None
    if cardinality is not None:
        if isinstance(cardinality, bool) or not isinstance(cardinality, Integral) or not 0 <= cardinality <= width:
            raise ValueError("cardinality must be an integer between 0 and the number of variables")
        if warm_start is not None:
            raise ValueError("Choose either the cardinality-preserving mixer or warm_start")
        feasible_bits = (tuple(i < cardinality for i in range(width)) if feasible_initial is None
                         else _ordered_values(feasible_initial))
        if len(feasible_bits) != width or any(bit not in (0, 1) for bit in feasible_bits) or sum(feasible_bits) != cardinality:
            raise ValueError("feasible_initial must have the requested number of ones")
    elif feasible_initial is not None:
        raise ValueError("feasible_initial requires cardinality")
    if warm_start is not None:
        if np.ma.is_masked(warm_start):
            raise ValueError("warm_start must not contain masked probabilities")
        relaxed = np.asarray(warm_start)
        if relaxed.shape != (width,) or relaxed.dtype.kind not in "iuf" or not np.isfinite(relaxed).all() or np.any(
            (relaxed < 0) | (relaxed > 1)
        ):
            raise ValueError("warm_start must give one probability in [0, 1] per variable")
        # Promote before clipping and taking roots, including for float16 inputs.
        relaxed = relaxed.astype(float, copy=False)
        warm_angles = 2 * np.arcsin(np.sqrt(np.clip(relaxed, 0.05, 0.95)))

    fields, couplings = ising_terms(problem)
    if cost_scale is None:
        # Scale the phase angles and keep reported energies in the original QUBO units.
        cost_scale = max([abs(field) for field in fields] + [abs(weight) for _, _, weight in couplings]) or 1.0
    if isinstance(cost_scale, bool) or not isinstance(cost_scale, Real):
        raise ValueError("cost_scale must be finite and positive")
    try:
        cost_scale = float(cost_scale)
    except OverflowError as error:
        raise ValueError("cost_scale must be finite and positive") from error
    if not isfinite(cost_scale) or cost_scale <= 0:
        raise ValueError("cost_scale must be finite and positive")

    def circuit_at(values):
        return circuit_for_angles(fields, couplings, cost_scale, values, feasible_bits=feasible_bits, warm_angles=warm_angles)

    probabilities = None
    evaluations, converged = 1, None
    if backend == "simulator":
        energies = energy_vector(problem)
        order = None if fraction == 1 else np.argsort(energies, kind="stable")
        infeasible = None
        if cardinality is not None:
            infeasible = np.bitwise_count(np.arange(energies.size, dtype=np.uint32)) != cardinality

        def distribution(state):
            prob = exact_probabilities(state)
            if infeasible is not None:
                # An ideal XY mixer conserves Hamming weight. Tiny numerical leakage
                # could otherwise account for the entire low-energy CVaR tail.
                prob[infeasible] = 0.0
                prob /= prob.sum()
            return prob

        def score(prob):
            return mean_energy(problem, energies, prob) if order is None else lower_tail_mean(energies, prob, fraction, order)

        if max_rounds:
            trained = minimize(lambda values: score(distribution(circuit_at(values))), angles, method="COBYLA",
                               options={"maxiter": int(max_rounds), "tol": 1e-8})
            angles, evaluations, converged = trained.x, int(trained.nfev), bool(trained.success)
        circuit = circuit_at(angles)
        probabilities = distribution(circuit)
        # Report exact local expectations and draw a separate finite sample for candidate solutions.
        mean = mean_energy(problem, energies, probabilities)
        tail = mean if order is None else score(probabilities)
        draws = np.random.default_rng(seed).multinomial(int(shots), probabilities / probabilities.sum())
        counts = {format(int(index), f"0{width}b"): int(draws[index]) for index in np.flatnonzero(draws)}
        record = None
    else:
        validate_cloud_energies(problem)
        circuit = circuit_at(angles)
        measured = circuit.copy()
        measured.measure_all()
        (counts,), record = run_counts([measured], backend=backend, shots=shots, timeout=timeout, task_name="QAOA")
        record["task_id"] = record["groups"][0]["task_id"]
    try:
        sampled_mean, sampled_tail, best, value, feasible_rate = _count_metrics(problem, counts, fraction, cardinality)
    except (ArithmeticError, ValueError) as error:
        if record is None:
            raise
        raise AlgorithmExecutionError(f"Could not score QAOA measurements: {error}", record) from error
    if backend != "simulator":
        mean, tail = sampled_mean, sampled_tail
    return QAOAResult(tuple(map(float, angles)), mean, tail, counts, best, value, feasible_rate, circuit,
                      evaluations, converged, record, probabilities)

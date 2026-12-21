"""Public maximum-likelihood amplitude estimation and count-only replay.

Circuit execution yields one histogram per Grover power. This module fits
the success probability from hits and actual shot totals and can return
likelihood-ratio intervals. Archived observations enter the same fit.
"""

from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass
from math import asin, sqrt
from numbers import Integral, Real
from typing import Optional

import numpy as np
from qiskit import QuantumCircuit
from scipy.optimize import brentq, minimize_scalar
from scipy.special import xlogy
from scipy.stats import chi2

from ..exceptions import AlgorithmExecutionError
from ..execution.backends import run_counts
from ..implementations.qiskit.amplitude_estimation import amplification_circuits


@dataclass(frozen=True)
class AmplitudeEstimationResult:
    """Success estimate, actual observations, and fit diagnostics."""

    amplitude: float
    powers: tuple[int, ...]
    hits: tuple[int, ...]
    shots: tuple[int, ...]
    backend: str
    record: Optional[dict]
    confidence_level: Optional[float] = None
    confidence_intervals: Optional[tuple[tuple[float, float], ...]] = None
    binomial_deviance: Optional[float] = None


def _integers(values, name, minimum):
    # The three columns are joined by position. Never interpret keys or raw bytes as observations.
    if isinstance(values, (Mapping, Set, str, bytes, bytearray, memoryview)):
        raise ValueError(f"{name} must be an ordered sequence of integers")
    try:
        values = tuple(values)
    except TypeError as error:
        raise ValueError(f"{name} must be a nonempty sequence of integers") from error
    if not values:
        raise ValueError(f"{name} must be a nonempty sequence of integers")
    if any(isinstance(value, bool) or not isinstance(value, Integral) for value in values):
        raise TypeError(f"{name} must contain integers")
    if any(value < minimum for value in values):
        raise ValueError(f"{name} must contain integers greater than or equal to {minimum}")
    return tuple(int(value) for value in values)


def _validate_grid(grid_size, powers):
    # Sample the fastest oscillation densely before refining the likelihood peaks.
    minimum = 8 * (2 * max(powers) + 1) + 1 if any(powers) else 3
    if isinstance(grid_size, bool) or not isinstance(grid_size, Integral):
        raise TypeError("grid_size must be an integer")
    if grid_size < minimum:
        raise ValueError(f"grid_size must be an integer of at least {minimum} for these powers")
    return int(grid_size)


def _likelihood_model(powers, hits, shots):
    # Use x = 2*theta/pi so a pole is an integer multiple of 1/(2*m+1).
    frequencies = tuple(2 * power + 1 for power in powers)
    total_shots = sum(shots)
    misses = tuple(trials - count for count, trials in zip(hits, shots))
    # Per-shot log likelihood still weights groups by their actual sample sizes.
    successes = tuple(count / total_shots for count in hits)
    failures = tuple(count / total_shots for count in misses)

    def log_likelihood(point):
        total = np.zeros_like(point, dtype=float)
        for frequency, hit_weight, miss_weight in zip(frequencies, successes, failures):
            phase = (frequency * (np.pi / 2)) * point
            hit_probability = np.where(point == 1, 1.0, np.sin(phase) ** 2)
            miss_probability = np.where(point == 1, 0.0, np.cos(phase) ** 2)
            total += xlogy(hit_weight, hit_probability) + xlogy(miss_weight, miss_probability)
        return total

    poles = [np.array([0.0, 1.0])]
    # Split at zeros for events with positive counts, where likelihood vanishes.
    for frequency, hit_count, miss_count in zip(frequencies, hits, misses):
        if hit_count:
            poles.append(np.arange(2, frequency, 2) / frequency)
        if miss_count:
            poles.append(np.arange(1, frequency, 2) / frequency)
    return log_likelihood, np.unique(np.concatenate(poles))


def _basin_peaks(likelihood, poles, grid_size):
    grid = np.linspace(0.0, 1.0, grid_size)
    scores = likelihood(grid)
    peaks = []
    for left, right in zip(poles, poles[1:]):
        # Between active poles, the log likelihood is strictly concave.
        # Refine every basin, including narrow ones that contain no grid point.
        first = int(np.searchsorted(grid, left, side="right"))
        last = int(np.searchsorted(grid, right, side="left"))
        lower, upper = left, right
        if first < last:
            best = first + int(np.argmax(scores[first:last]))
            lower = grid[best - 1] if best > first else left
            upper = grid[best + 1] if best + 1 < last else right
            point, score = float(grid[best]), float(scores[best])
        else:
            point = float((left + right) / 2)
            score = float(likelihood(point))

        fitted = minimize_scalar(
            lambda x: -float(likelihood(x)), bounds=(lower, upper),
            method="bounded", options={"xatol": 1e-13},
        )
        if fitted.success and -fitted.fun > score:
            point, score = float(fitted.x), float(-fitted.fun)
        for boundary, endpoint_score in ((left, scores[0]), (right, scores[-1])):
            if boundary in (0.0, 1.0) and endpoint_score >= score:
                point, score = float(boundary), float(endpoint_score)
        peaks.append((left, right, point, score))
    return peaks


def _amplitude(point):
    return float(np.sin((np.pi / 2) * point) ** 2)


def _confidence_intervals(likelihood, peaks, maximum, total_shots, confidence):
    # Convert the likelihood-ratio cutoff to the same per-shot units as the fit.
    cutoff = maximum - float(chi2.ppf(confidence, df=1)) / (2 * total_shots)
    intervals = []
    for left, right, point, score in peaks:
        if score < cutoff:
            continue

        def shifted(x):
            # A pole interior to [0, 1] has zero likelihood.
            if x in (left, right) and 0.0 < x < 1.0:
                return -np.inf
            return float(likelihood(x)) - cutoff

        lower = left if shifted(left) >= 0 else brentq(shifted, left, point, xtol=1e-13)
        upper = right if shifted(right) >= 0 else brentq(shifted, point, right, xtol=1e-13)
        intervals.append((_amplitude(lower), _amplitude(upper)))
    return tuple(intervals)


def _fit(powers, hits, shots, grid_size, confidence=None):
    total_shots = sum(shots)
    direct = not any(powers)
    if direct:
        successes = sum(hits)
        amplitude = successes / total_shots
        if confidence is None:
            miss_probability = (total_shots - successes) / total_shots
            maximum = xlogy(amplitude, amplitude) + xlogy(miss_probability, miss_probability)
            return amplitude, None, float(maximum)
    likelihood, poles = _likelihood_model(powers, hits, shots)
    if direct:
        point = asin(sqrt(amplitude)) / (np.pi / 2)
        peaks = [(0.0, 1.0, point, float(likelihood(point)))]
    else:
        peaks = _basin_peaks(likelihood, poles, grid_size)
        point = max(peaks, key=lambda peak: peak[3])[2]
        amplitude = _amplitude(point)
    maximum = max(peak[3] for peak in peaks)
    intervals = None
    if confidence is not None:
        intervals = _confidence_intervals(likelihood, peaks, maximum, total_shots, confidence)
    return amplitude, intervals, maximum


def _binomial_deviance(hits, shots, fitted_score):
    # The saturated model gives each measurement group its own observed frequency.
    total_shots = sum(shots)
    saturated_score = sum(
        xlogy(hit / total_shots, hit / trials)
        + xlogy((trials - hit) / total_shots, (trials - hit) / trials)
        for hit, trials in zip(hits, shots)
    )
    return max(0.0, float(2 * total_shots * (saturated_score - fitted_score)))


def estimate_amplitude(
    powers: Sequence[int],
    hits: Sequence[int],
    shots: Sequence[int],
    grid_size: int = 200_001,
) -> float:
    """Fit the success probability a from measured counts and Grover powers.

    Supply equally sized ordered sequences of nonnegative Grover powers, successful
    hits, and positive actual shots, with one position per group and hits
    bounded by shots. A group at power m has ideal probability
    sin²((2m+1)θ), where a=sin²(θ).
    The grid_size argument controls the likelihood search, using at least
    8*(2*max(powers)+1)+1 points for nonzero powers.

    The return value is the fitted success probability. The ideal Grover
    model can have several equally likely solutions, especially when m=0
    is absent. The fit returns one maximizing value.
    """
    powers = _integers(powers, "powers", 0)
    hits = _integers(hits, "hits", 0)
    shots = _integers(shots, "shots", 1)
    grid_size = _validate_grid(grid_size, powers)
    if not len(powers) == len(hits) == len(shots) or any(h > s for h, s in zip(hits, shots)):
        raise ValueError("powers, hits and shots must have equal lengths with hits <= shots")
    return _fit(powers, hits, shots, grid_size)[0]


def amplitude_estimation(
    state_preparation: QuantumCircuit,
    grover_operator: Optional[QuantumCircuit] = None,
    *,
    objective_qubit: int,
    powers: Optional[Sequence[int]] = None,
    backend: str = "simulator",
    shots: int = 1024,
    seed: Optional[int] = None,
    timeout: Optional[float] = None,
    grid_size: int = 200_001,
    confidence_level: Optional[float] = None,
) -> AmplitudeEstimationResult:
    """Run grouped circuits and fit the probability of objective qubit |1>.

    Supply bound state preparation A and its matching Grover iterate Q.
    At each power m, the circuit measures the zero-based objective_qubit
    after Q**m A|0>.
    With powers=None, measure power zero when Q is omitted and use
    powers (0, 1, 2) when Q is supplied. Give powers in the intended measurement
    order. Explicit nonzero powers require Q.
    Barriers and bound unitary subcircuit instructions are permitted in both inputs.

    Choose the local simulator or a fixed QUAFU target via backend. The shots
    argument requests a sample count per power, seed controls local sampling,
    and timeout is the cloud wait limit in seconds. The grid_size argument
    sets the likelihood search resolution. Use estimate_amplitude for offline
    replay of archived hits and counts.

    The result contains the fitted probability, powers, hits, actual shots,
    and the cloud record when available. If fitting fails after a cloud job
    returns, AlgorithmExecutionError retains its job_id and record.
    A confidence_level strictly between 0 and 1 after float conversion
    adds approximate likelihood-ratio intervals using a chi-square cutoff
    with one degree of freedom. The intervals can be disjoint. The binomial
    model assumes ideal Grover probabilities and coverage is asymptotic.
    The binomial_deviance field gives twice the log-likelihood gap between
    the fitted Grover model and separate empirical probabilities for each
    group. Larger values indicate greater disagreement with that model.
    With only one direct measurement group the deviance is zero by design.
    """
    if powers is None:
        powers = (0,) if grover_operator is None else (0, 1, 2)
    powers = _integers(powers, "powers", 0)
    if grover_operator is None and any(powers):
        raise ValueError("grover_operator is required for nonzero powers")
    grid_size = _validate_grid(grid_size, powers)
    if confidence_level is not None:
        # SciPy needs a floating-point quantile. Check again after conversion:
        # a rational strictly inside the interval can round to either endpoint.
        if (isinstance(confidence_level, (bool, np.bool_)) or not isinstance(confidence_level, Real)
                or not 0 < confidence_level < 1):
            raise ValueError("confidence_level must be None or a real number strictly between 0 and 1")
        confidence_level = float(confidence_level)
        if not 0 < confidence_level < 1:
            raise ValueError("confidence_level must remain strictly between 0 and 1 as a float")
    circuits = amplification_circuits(state_preparation, grover_operator, objective_qubit, powers)
    counts, record = run_counts(
        circuits, backend=backend, shots=shots, seed=seed, timeout=timeout,
        task_name="QUAFU amplitude estimation",
    )
    # Each binomial observation uses the shots actually returned for its power.
    hits = tuple(sample.get("1", 0) for sample in counts)
    totals = tuple(sum(sample.values()) for sample in counts)
    try:
        amplitude, intervals, fitted_score = _fit(powers, hits, totals, grid_size, confidence_level)
        deviance = _binomial_deviance(hits, totals, fitted_score)
    except (ArithmeticError, RuntimeError, TypeError, ValueError) as error:
        if record is None:
            raise
        raise AlgorithmExecutionError(f"Could not fit amplitude measurements: {error}", record) from error
    return AmplitudeEstimationResult(
        amplitude, powers, hits, totals, backend, record, confidence_level, intervals, deviance,
    )

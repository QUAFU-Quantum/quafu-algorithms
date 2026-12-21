"""Public Grover search over a small score table.

This module controls the threshold and iteration schedule and interprets each
batch of counts. The Qiskit implementation builds the amplification circuits.
"""

from dataclasses import dataclass
from fractions import Fraction
from math import ceil, isfinite, sqrt
from numbers import Integral, Rational, Real
from typing import Optional, Union

import numpy as np

from ..execution.backends import run_counts, validate_backend
from ..implementations.qiskit.grover_adaptive import grover_circuit

Score = Union[int, float, Fraction]


@dataclass(frozen=True)
class GroverRound:
    """The threshold, amplification steps, candidate and full histogram of one round."""

    threshold: Score
    iterations: int
    candidate_index: int
    improved: bool
    counts: dict[str, int]
    shots_returned: int
    hits: int

    @property
    def hit_rate(self) -> float:
        return self.hits / self.shots_returned


@dataclass(frozen=True)
class GroverAdaptiveResult:
    """Best observed candidate, threshold history and optional cloud task records."""

    index: Optional[int]
    score: Optional[Score]
    thresholds: tuple[Score, ...]
    draws: int
    iterations: int
    rounds: tuple[GroverRound, ...]
    stop_reason: str
    record: Optional[dict] = None


def _integer(value, name, minimum):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return int(value)


def _finite_score(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    if isinstance(value, Rational):
        exact = int(value) if isinstance(value, Integral) else Fraction(value)
        # Keep the previous float representation whenever it is exact.
        try:
            numeric = float(exact)
        except OverflowError:
            return exact
        return numeric if numeric == exact else exact
    try:
        numeric = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} must be a finite real number") from error
    if not isfinite(numeric) or numeric != value:
        raise ValueError(f"{name} must be a finite real number representable without precision loss")
    return numeric


def _score_table(scores):
    if np.ma.is_masked(scores):
        raise ValueError("scores must not contain masked values")
    table = np.asarray(scores, dtype=object)
    size = table.size
    if table.ndim != 1 or size < 2 or size & (size - 1):
        raise ValueError("scores must be a finite one-dimensional real table of length 2**n, n >= 1")
    return tuple(_finite_score(value, "scores") for value in table)


def grover_adaptive_search(
    scores, max_failures=5, rng=None, backend="simulator", shots=1024,
    threshold=None, iterations=None, max_rounds=None, *, timeout=None,
) -> GroverAdaptiveResult:
    """Find an improved score in a one-dimensional table of 2**n finite scores, n >= 1.

    The table index labels a computational basis state. Lower scores are better,
    and all scores are available when constructing the phase oracle. Without an
    explicit threshold, a uniform initial candidate supplies the first score.
    With an explicit threshold, result.index and result.score stay None until a
    measured candidate strictly beats it.

    Each round samples one candidate from the returned histogram. A strict
    improvement lowers the threshold and resets the iteration window. Otherwise
    the window grows up to sqrt(N), unless iterations fixes the number of
    amplification steps. max_failures bounds consecutive misses, and max_rounds
    optionally bounds the total number of measurement rounds. rng controls the
    classical choices and the local sampling seed.
    If no score can beat the threshold, adaptive search stops before submitting
    another circuit. Set both iterations and max_rounds to request diagnostic
    sampling with a fixed iteration count even when no score can improve.
    Non-exactly representable integer and rational scores retain their exact
    values in comparisons, thresholds and results.

    backend="simulator" samples locally. A fixed QUAFU target submits one task
    group per round, at the requested shots per circuit. The result includes
    measured counts and hit rates by round and retains the cloud task records.
    If a later round fails, its exception carries completed_rounds and
    completed_records for the already completed cloud tasks.
    The best score is an observed result from a finite search.
    """
    values = _score_table(scores)
    max_failures = _integer(max_failures, "max_failures", 1)
    shots = _integer(shots, "shots", 1)
    if iterations is not None:
        iterations = _integer(iterations, "iterations", 0)
    if max_rounds is not None:
        max_rounds = _integer(max_rounds, "max_rounds", 1)
    validate_backend(backend)
    if timeout is not None and (
        isinstance(timeout, (bool, np.bool_)) or not isinstance(timeout, Real)
        or not isfinite(timeout) or timeout < 0
    ):
        raise ValueError("timeout must be None or a finite nonnegative number of seconds")
    if rng is None:
        rng = np.random.default_rng()
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a NumPy Generator")

    size = len(values)
    best_index = None
    draws = 0
    if threshold is None:
        # The initial uniform draw is the incumbent before any amplification.
        best_index = int(rng.integers(size))
        threshold = values[best_index]
        draws = 1
    else:
        threshold = _finite_score(threshold, "threshold")

    thresholds = [threshold]
    rounds = []
    records = []
    consecutive_failures = 0
    iteration_window = 1.0
    stop_reason = "max_failures"
    width = (size - 1).bit_length()

    while consecutive_failures < max_failures:
        if max_rounds is not None and len(rounds) >= max_rounds:
            stop_reason = "max_rounds"
            break
        # The oracle marks basis indices with strictly better scores, excluding ties.
        marked = [index for index, value in enumerate(values) if value < threshold]
        if not marked and (iterations is None or max_rounds is None):
            stop_reason = "no_better_candidates"
            break
        # Random iteration counts avoid repeatedly overshooting the amplification peak.
        count = iterations if iterations is not None else int(rng.integers(ceil(iteration_window)))
        circuit = grover_circuit(width, marked, count)
        seed = int(rng.integers(np.iinfo(np.int64).max)) if backend == "simulator" else None
        try:
            (counts,), record = run_counts(
                [circuit], backend=backend, shots=shots, seed=seed, timeout=timeout,
                task_name="Grover adaptive search",
            )
        except Exception as error:
            if records:
                error.completed_records = tuple(records)
                error.completed_rounds = tuple(rounds)
            raise
        if record is not None:
            records.append(record)

        # Count keys put c[0] on the right, so their binary values are table indices.
        indices = [int(bits, 2) for bits in counts]
        weights = np.asarray(list(counts.values()), dtype=float)
        actual = sum(counts.values())
        # Draw one observed shot for the update instead of ranking the whole histogram.
        candidate = int(rng.choice(indices, p=weights / actual))
        score = values[candidate]
        hits = sum(counts.get(f"{index:0{width}b}", 0) for index in marked)
        improved = score < threshold
        rounds.append(GroverRound(threshold, count, candidate, improved, counts, actual, hits))

        if improved:
            best_index = candidate
            threshold = score
            thresholds.append(score)
            consecutive_failures = 0
            iteration_window = 1.0
        else:
            consecutive_failures += 1
            # Grow the window gradually and cap it at the search-space scale.
            iteration_window = min(iteration_window * 8 / 7, sqrt(size))

    return GroverAdaptiveResult(
        index=best_index,
        score=None if best_index is None else values[best_index],
        thresholds=tuple(thresholds),
        draws=draws + len(rounds),
        iterations=sum(round_.iterations for round_ in rounds),
        rounds=tuple(rounds),
        stop_reason=stop_reason,
        record={"target": backend, "rounds": tuple(records)} if records else None,
    )

"""Build QAOA circuits and score binary states for the public solver.

Translate QUBO coefficients into Ising rotations, construct the chosen
mixer, and provide local energy and lower-tail calculations.
"""

from fractions import Fraction
from math import isfinite
from sys import float_info

import numpy as np
from qiskit import QuantumCircuit

from ...problems import _sum_weights


def ising_terms(problem):
    # Substitute x_i=(1-Z_i)/2; the resulting constant contributes only a global phase.
    field_terms = [[] for _ in range(problem.num_variables)]
    for i, weight in problem.linear:
        field_terms[i].append(-weight / 2)
    couplings = []
    for i, j, weight in problem.quadratic:
        field_terms[i].append(-weight / 4)
        field_terms[j].append(-weight / 4)
        couplings.append((i, j, weight / 4))
    return np.array([_sum_weights(terms) for terms in field_terms]), couplings


def validate_cloud_energies(problem):
    """Catch provable energy overflows without enumerating an exponential state space."""
    if problem.quadratic:
        # Check an attainable energy, since a sum of coefficient magnitudes
        # could reject a valid model whose linear and quadratic terms cancel.
        problem.energy((1,) * problem.num_variables)
    else:
        # For a linear objective the sign of each coefficient gives both extrema.
        for positive in (True, False):
            _sum_weights([problem.offset] + [w for _, w in problem.linear if (w > 0) == positive])


def _energy_units(problem):
    masks = [(0, problem.offset)]
    masks.extend((1 << i, weight) for i, weight in problem.linear)
    masks.extend(((1 << i) | (1 << j), weight) for i, j, weight in problem.quadratic)
    # Float coefficients are dyadic; summing their integer units avoids nested cancellation.
    ratios = [(mask, *weight.as_integer_ratio()) for mask, weight in masks]
    denominator = max(divisor for _, _, divisor in ratios)
    units = [(mask, numerator * (denominator // divisor)) for mask, numerator, divisor in ratios]
    return units, denominator


def _state_total(units, state):
    return sum(unit for mask, unit in units if (state & mask) == mask)


def _float_energies(totals, denominator, size):
    try:
        return np.fromiter((total / denominator for total in totals), dtype=float, count=size)
    except OverflowError as error:
        raise ValueError("QUBO energy exceeds the finite float range") from error


def sampled_energies(problem, keys):
    """Return exact integer totals for ranking and energies in the original QUBO units."""
    units, denominator = _energy_units(problem)
    totals = [_state_total(units, int(key, 2)) for key in keys]
    return totals, _float_energies(totals, denominator, len(keys))


def energy_vector(problem):
    """Return the original QUBO energy at each computational-basis index."""

    size = 1 << problem.num_variables
    units, denominator = _energy_units(problem)
    absolute_bound = sum(abs(unit) for _, unit in units)
    limb_base = 1 << 52
    wide = absolute_bound > np.iinfo(np.int64).max
    if wide and (absolute_bound > limb_base**2 or len(units) >= 1 << 11):
        # Coefficients with a wider range still use exact sums before rounding.
        totals = (_state_total(units, state) for state in range(size))
        return _float_energies(totals, denominator, size)

    exponent = denominator.bit_length() - 1
    if wide:
        # Two limbs keep dense QUBOs vectorized. Their final high and low values
        # each fit exactly in a float, so only the addition rounds their sum.
        limbs = [(mask, *divmod(unit, limb_base)) for mask, unit in units]
    block_size = 1 << 16
    energy = np.empty(size)
    for start in range(0, size, block_size):
        stop = min(start + block_size, size)
        states = np.arange(start, stop, dtype=np.uint32)
        if wide:
            _, offset_high, offset_low = limbs[0]
            high = np.full(len(states), offset_high, dtype=np.int64)
            low = np.full(len(states), offset_low, dtype=np.int64)
            for mask, unit_high, unit_low in limbs[1:]:
                selected = (states & mask) == mask
                high += np.int64(unit_high) * selected
                low += np.int64(unit_low) * selected
            high += low >> 52
            total = high.astype(float) * limb_base + (low & (limb_base - 1)).astype(float)
        else:
            total = np.full(len(states), units[0][1], dtype=np.int64)
            for mask, unit in units[1:]:
                total += np.int64(unit) * ((states & mask) == mask)
            total = total.astype(float)
        energy[start:stop] = np.ldexp(total, -exponent)
    return energy


def _weighted_sum(energies, weights):
    # Roundoff in the total mass can overflow a dot product near float limits.
    # Both callers retry nonfinite results with a range-safe calculation.
    with np.errstate(over="ignore", invalid="ignore"):
        return float(energies @ weights)


def mean_energy(problem, energies, weights, *, counts=None):
    """Evaluate the QUBO mean, retaining small terms after large cancellations."""
    if not problem.linear and not problem.quadratic:
        return problem.offset
    mean = _weighted_sum(energies, weights)
    scale = max(
        abs(problem.offset),
        max((abs(weight) for _, weight in problem.linear), default=0.0),
        max((abs(weight) for _, _, weight in problem.quadratic), default=0.0),
    )
    # Keep the vectorized path unless cancellation has consumed about half the mantissa.
    if isfinite(mean) and abs(mean) >= scale * 2**-26:
        return mean

    # A sum of rounded basis energies cannot recover their lost terms. Reduce
    # the original coefficients against their activation probabilities instead.
    if counts is None:
        total = Fraction(float(weights.sum()))

        def mass(low, high=None):
            if high is None:
                selected = weights.reshape(-1, 2, 1 << low)[:, 1, :]
            else:
                selected = weights.reshape(-1, 2, 1 << (high - low - 1), 2, 1 << low)[:, 1, :, 1, :]
            return Fraction(float(selected.sum()))
    else:
        seen = [(int(bits, 2), int(count)) for bits, count in counts.items() if count]
        total = sum(count for _, count in seen)

        def mass(low, high=None):
            mask = 1 << low
            if high is not None:
                mask |= 1 << high
            return sum(count for state, count in seen if state & mask == mask)

    terms = [Fraction(problem.offset) * total]
    terms.extend(Fraction(weight) * mass(i) for i, weight in problem.linear)
    terms.extend(Fraction(weight) * mass(i, j) for i, j, weight in problem.quadratic)
    return float(sum(terms) / total)


def _exchange_edges(width):
    pairs = [(i, i + 1) for i in range(width - 1)]
    if width > 2:
        pairs.append((width - 1, 0))
    return pairs


def _cost_phase(gamma, weight, scale):
    weight = float(weight)
    if not gamma or not weight:
        return 0.0
    ratio = weight / scale
    phase = (gamma * ratio) * 2.0
    if not isfinite(phase) or abs(ratio) < float_info.min or abs(phase) < 2 * float_info.min:
        # A ratio can overflow or underflow even if the final product is representable.
        try:
            phase = float(2 * Fraction(gamma) * Fraction(weight) / Fraction(scale))
        except OverflowError as error:
            raise ValueError("The normalized QAOA cost phase must be finite") from error
    return phase


def circuit_for_angles(fields, couplings, scale, theta, *, feasible_bits, warm_angles):
    """Build the unmeasured, fixed-angle circuit returned by QAOA."""

    width = len(fields)
    depth = len(theta) // 2
    circuit = QuantumCircuit(width, name="qaoa")
    if feasible_bits is not None:
        for i, value in enumerate(feasible_bits):
            if value:
                circuit.x(i)
    elif warm_angles is not None:
        for i, angle in enumerate(warm_angles):
            circuit.ry(angle, i)
    else:
        circuit.h(range(width))

    for gamma, beta in zip(map(float, theta[:depth]), map(float, theta[depth:])):
        if not isfinite(gamma) or not isfinite(beta):
            raise ValueError("QAOA angles must be representable as finite floats")
        field_phases = [(i, _cost_phase(gamma, weight, scale)) for i, weight in enumerate(fields) if weight]
        coupling_phases = [(i, j, _cost_phase(gamma, weight, scale)) for i, j, weight in couplings]
        mixing_phase = beta if feasible_bits is not None else 2.0 * beta
        if not isfinite(mixing_phase):
            raise ValueError("The QAOA mixer phase must be finite")
        for i, phase in field_phases:
            circuit.rz(phase, i)
        for i, j, phase in coupling_phases:
            circuit.rzz(phase, i, j)
        if feasible_bits is not None:
            # Each RXX/RYY pair commutes and preserves the number of ones.
            for i, j in _exchange_edges(width):
                circuit.rxx(mixing_phase, i, j)
                circuit.ryy(mixing_phase, i, j)
        elif warm_angles is not None:
            for i, angle in enumerate(warm_angles):
                circuit.ry(-angle, i)
                circuit.rz(-mixing_phase, i)
                circuit.ry(angle, i)
        else:
            circuit.rx(mixing_phase, range(width))
    return circuit


def lower_tail_mean(energies, weights, fraction, order=None):
    order = np.argsort(energies, kind="stable") if order is None else order
    if energies[order[0]] == energies[order[-1]]:
        return float(energies[order[0]])
    sorted_weights = weights[order]
    # Include only the fraction of the boundary mass needed to reach alpha.
    cumulative = np.cumsum(sorted_weights)
    before = np.concatenate(([0.0], cumulative[:-1]))
    selected = np.clip(fraction - before, 0.0, sorted_weights)
    mass = selected / fraction
    sorted_energies = energies[order]
    tail = _weighted_sum(sorted_energies, mass)
    if isfinite(tail):
        return tail
    # Normalize in scaled units and keep the average in its convex range.
    scale = max(abs(sorted_energies[0]), abs(sorted_energies[-1]))
    scaled = sorted_energies / scale
    average = np.average(scaled, weights=mass)
    return float(np.clip(average, scaled[0], scaled[-1]) * scale)

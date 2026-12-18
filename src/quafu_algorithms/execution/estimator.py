"""Expectation values from validated basis measurements."""

from fractions import Fraction
from math import fsum, isfinite


def sum_expectation_terms(terms) -> float:
    """Accumulate finite real weighted expectations without cancellation loss."""
    terms = tuple(terms)
    if not all(isfinite(term) for term in terms):
        raise ValueError("Energy contributions must be finite")
    try:
        return fsum(terms)
    except OverflowError:
        # fsum can overflow an intermediate partial sum even with a finite final result.
        try:
            return float(sum(map(Fraction, terms)))
        except OverflowError as error:
            raise ValueError("Energy is outside the finite floating-point range") from error


def z_parity_sum(counts, classical_bits, n_clbits: int) -> int:
    """Return the signed count sum for classical bits in c0-rightmost keys."""
    positions = tuple(n_clbits - 1 - bit for bit in classical_bits)
    return sum(
        (-1) ** sum(bits[index] == "1" for index in positions) * count
        for bits, count in counts.items()
    )

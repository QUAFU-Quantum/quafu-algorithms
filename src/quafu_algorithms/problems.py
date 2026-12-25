"""Problem representations shared by the package's optimization interfaces."""

from collections import defaultdict
from collections.abc import Mapping, Set
from dataclasses import dataclass
from fractions import Fraction
from math import fsum, isfinite
from numbers import Integral, Real


def _weight(value):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("QUBO coefficients must be finite real numbers")
    try:
        numeric = float(value)
    except OverflowError as error:
        raise ValueError("QUBO coefficients must be finite real numbers") from error
    if not isfinite(numeric):
        raise ValueError("QUBO coefficients must be finite real numbers")
    return numeric


def _sum_weights(weights):
    """Accumulate coefficients, including sums whose partial totals exceed float range."""
    try:
        return fsum(weights)
    except OverflowError:
        # fsum can overflow partway even if later terms cancel the excess.
        try:
            return float(sum(map(Fraction, weights)))
        except OverflowError as error:
            raise ValueError("The sum of QUBO coefficients exceeds the finite float range") from error


def _variable_count(size):
    if isinstance(size, bool) or not isinstance(size, Integral) or size < 1:
        raise ValueError("num_variables must be a positive integer")
    return int(size)


def _variable_index(value, size):
    if isinstance(value, bool) or not isinstance(value, Integral) or not 0 <= value < size:
        raise ValueError(f"QUBO index must be between 0 and {size - 1}")
    return int(value)


def _ordered_values(values):
    if isinstance(values, (Mapping, Set, str, bytes, bytearray)):
        raise ValueError("Provide an ordered sequence of values")
    try:
        return tuple(values)
    except TypeError as error:
        raise ValueError("Provide an ordered sequence of values") from error


def _linear_terms(terms, size):
    # Iterating a mapping yields variable indices, never the dense weights.
    if isinstance(terms, Mapping):
        return terms.items()
    entries = tuple(terms)
    if not entries or not isinstance(entries[0], Real):
        return entries
    if isinstance(terms, (Set, bytes, bytearray)) or len(entries) != size:
        raise ValueError("A dense linear QUBO vector needs num_variables ordered coefficients")
    return enumerate(entries)


def _quadratic_terms(terms):
    if isinstance(terms, Mapping):
        for pair, weight in terms.items():
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise ValueError("Quadratic QUBO keys must be (i, j) pairs")
            yield pair[0], pair[1], weight
    else:
        yield from terms


@dataclass(frozen=True)
class QUBOProblem:
    """Minimize offset + sum(h[i]*x[i]) + sum(J[i,j]*x[i]*x[j]) over binary x.

    Linear terms accept an ordered vector of weights, (i, weight) pairs or
    {i: weight}. Quadratic terms accept (i, j, weight) triples or {(i, j): weight}.
    """

    num_variables: int
    quadratic: tuple = ()
    linear: tuple = ()
    offset: float = 0.0

    def __post_init__(self):
        size = _variable_count(self.num_variables)
        linear = defaultdict(list)
        quadratic = defaultdict(list)
        for term in _linear_terms(self.linear, size):
            vertex, weight = _ordered_values(term)
            linear[_variable_index(vertex, size)].append(_weight(weight))
        for term in _quadratic_terms(self.quadratic):
            left, right, weight = _ordered_values(term)
            first, second = sorted((_variable_index(left, size), _variable_index(right, size)))
            if first == second:
                linear[first].append(_weight(weight))
            else:
                quadratic[first, second].append(_weight(weight))
        linear = ((i, _sum_weights(weights)) for i, weights in sorted(linear.items()))
        quadratic = ((i, j, _sum_weights(weights)) for (i, j), weights in sorted(quadratic.items()))
        object.__setattr__(self, "num_variables", int(size))
        object.__setattr__(self, "linear", tuple((i, w) for i, w in linear if w))
        object.__setattr__(self, "quadratic", tuple((i, j, w) for i, j, w in quadratic if w))
        object.__setattr__(self, "offset", _weight(self.offset))

    def energy(self, values):
        bits = _ordered_values(values)
        if len(bits) != self.num_variables or any(bit not in (0, 1) for bit in bits):
            raise ValueError("Provide one binary value per QUBO variable")
        # Select active coefficients without casting them to the input bits' dtype.
        return _sum_weights(
            [self.offset] + [w for i, w in self.linear if bits[i]]
            + [w for i, j, w in self.quadratic if bits[i] and bits[j]]
        )

    @classmethod
    def from_maxcut(cls, num_variables, edges):
        """Represent a weighted cut maximization as negative cut weight."""
        size = _variable_count(num_variables)
        linear, quadratic = [], []
        for left, right, weight in edges:
            i, j, w = _variable_index(left, size), _variable_index(right, size), _weight(weight)
            if i != j:
                linear.extend(((i, -w), (j, -w)))
                quadratic.append((i, j, 2 * w))
        return cls(size, quadratic, linear)

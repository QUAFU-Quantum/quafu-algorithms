"""Problem representations shared by the package's optimization interfaces."""

from collections import defaultdict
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


@dataclass(frozen=True)
class QUBOProblem:
    """Minimize offset + sum(h[i]*x[i]) + sum(J[i,j]*x[i]*x[j]) over binary x."""

    num_variables: int
    quadratic: tuple = ()
    linear: tuple = ()
    offset: float = 0.0

    def __post_init__(self):
        size = _variable_count(self.num_variables)
        linear = defaultdict(list)
        quadratic = defaultdict(list)
        # Match the SDK's terms format, which also accepts a dense linear vector.
        linear_terms = tuple(self.linear)
        if linear_terms and isinstance(linear_terms[0], Real):
            if len(linear_terms) != size:
                raise ValueError("A dense linear QUBO vector needs num_variables coefficients")
            linear_terms = tuple(enumerate(linear_terms))
        for vertex, weight in linear_terms:
            linear[_variable_index(vertex, size)].append(_weight(weight))
        for left, right, weight in self.quadratic:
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
        bits = tuple(values)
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

"""Internal request contract for a single bound circuit and its readout."""

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class CircuitRequest:
    """Serialize one circuit with its expected logical-to-classical bit map."""

    qasm: str
    name: str
    n_clbits: int
    expected_measurements: Mapping[int, int]

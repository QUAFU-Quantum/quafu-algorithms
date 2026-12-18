"""Public result object for VQE energy estimation and optimization."""

from dataclasses import dataclass
from typing import Optional

from qiskit import QuantumCircuit


@dataclass(frozen=True)
class VQEResult:
    """Energy, bound circuit, angle values and execution metadata."""

    energy: float
    theta: tuple[float, ...]
    circuit: QuantumCircuit
    n_circuits: int
    evaluations: int
    converged: Optional[bool]
    message: str
    record: Optional[dict] = None

    @property
    def n_qubits(self) -> int:
        return self.circuit.num_qubits

    @property
    def n_two_qubit_gates(self) -> int:
        return sum(item.operation.num_qubits == 2 and item.operation.name != "barrier" for item in self.circuit.data)

"""Optimize the energy of a one-qubit teaching Hamiltonian with VQE."""

from qiskit import QuantumCircuit
from qiskit.circuit import Parameter

from quafu_algorithms import vqe


def main():
    hamiltonian = {"Z": -0.8, "X": -0.6}
    theta = Parameter("theta")
    ansatz = QuantumCircuit(1)
    ansatz.ry(theta, 0)

    result = vqe(hamiltonian, ansatz, initial=[1.0])
    print(f"Optimized energy: {result.energy:.6f}")
    print(f"Angle: {result.theta[0]:.4f} rad")
    print(f"Converged: {result.converged}")


if __name__ == "__main__":
    main()

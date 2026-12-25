"""Check VQE energies, trial-state limitations and Pauli measurement conventions offline."""

import unittest
from math import pi
from unittest.mock import patch

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.quantum_info import Statevector

from quafu_algorithms import vqe
from quafu_algorithms.implementations.qiskit.vqe_measurements import (
    energy_from_counts,
    measurement_circuits,
    measurement_groups,
)


class VQESampleTests(unittest.TestCase):
    def test_missing_angle_fails_before_optimization_or_submission(self):
        ansatz = QuantumCircuit(1)
        ansatz.ry(Parameter("angle"), 0)
        for stored in (0.0, pi):
            initial = np.ma.array([stored], mask=[True])
            for backend, rounds in (("simulator", 0), ("simulator", 10), ("Baihua", 0)):
                with self.subTest(stored=stored, backend=backend, rounds=rounds), patch(
                    "quafu_algorithms.implementations.qiskit.vqe.sample_quafu"
                ) as sample:
                    with self.assertRaisesRegex(ValueError, "masked"):
                        vqe({"Z": 1}, ansatz, initial=initial, backend=backend, max_rounds=rounds)
                    sample.assert_not_called()
            initial.mask = False
            expected = 1.0 if stored == 0 else -1.0
            self.assertAlmostEqual(vqe({"Z": 1}, ansatz, initial=initial, max_rounds=0).energy, expected)

    def test_finite_pauli_energies_survive_scaling_and_cancellation(self):
        cases = (
            ({"Z": 1e308}, 1e308),
            ({"II": 1e16, "ZI": 1.0, "IZ": -1e16}, 1.0),
            ({"III": 1e308, "IZI": 1e308, "ZII": -1e308}, 1e308),
        )
        for terms, energy in cases:
            width = len(next(iter(terms)))
            with self.subTest(terms=terms):
                self.assertEqual(vqe(terms, QuantumCircuit(width), max_rounds=0).energy, energy)
                receipt = [
                    {"basis": basis, "labels": labels, "bit_order": "c0_rightmost",
                     "shots_returned": 2, "counts": {"0" * width: 2}}
                    for basis, labels in measurement_groups(terms).items()
                ]
                self.assertEqual(energy_from_counts(terms, receipt), energy)

    def test_rejects_reset_inside_composite_state_preparation(self):
        preparation = QuantumCircuit(2)
        preparation.h(0)
        preparation.cx(0, 1)
        preparation.reset(0)
        ansatz = QuantumCircuit(2)
        ansatz.append(preparation.to_instruction(), [0, 1])

        with self.assertRaisesRegex(ValueError, "reset"):
            vqe({"ZI": 1.0}, ansatz, max_rounds=0)

    def test_noncommuting_hamiltonian(self):
        terms = {"I": 0.7, "Z": 0.3, "X": 0.4}
        ansatz = QuantumCircuit(1)
        ansatz.ry(Parameter("angle"), 0)

        result = vqe(terms, ansatz, initial=[0.0])
        self.assertTrue(result.converged)
        self.assertAlmostEqual(result.energy, 0.2, places=8)
        self.assertEqual(measurement_groups(terms), {"X": ["X"], "Z": ["Z"]})
        fixed = vqe(terms, ansatz, initial=result.theta, max_rounds=0)
        self.assertAlmostEqual(fixed.energy, result.energy, places=10)
        self.assertEqual(fixed.evaluations, 1)

    def test_entangled_ground_state_and_multiple_measurement_groups(self):
        terms = {"XXX": -1.0, "IZZ": -1.0, "ZZI": -1.0}
        ansatz = QuantumCircuit(3)
        ansatz.ry(Parameter("alpha"), 0)
        ansatz.cx(0, 1)
        ansatz.cx(0, 2)
        ansatz.ry(Parameter("beta"), 1)

        result = vqe(terms, ansatz, initial=[0.3, -0.4])
        self.assertTrue(result.converged)
        self.assertAlmostEqual(result.energy, -3.0, places=8)
        self.assertEqual(len(result.theta), 2)

        groups = measurement_groups(terms)
        self.assertEqual(groups, {"XXX": ["XXX"], "ZZZ": ["IZZ", "ZZI"]})
        expected_counts = {
            "XXX": {"000": 32, "011": 32, "101": 32, "110": 32},
            "ZZZ": {"000": 64, "111": 64},
        }
        circuits = measurement_circuits(ansatz.assign_parameters([pi / 2, 0]), groups)
        records = []
        for (basis, labels), circuit in zip(groups.items(), circuits):
            state = Statevector(circuit.remove_final_measurements(inplace=False))
            counts = expected_counts[basis]
            for value, probability in state.probabilities_dict().items():
                self.assertAlmostEqual(probability, counts.get(value, 0) / 128)
            records.append({
                "basis": basis,
                "labels": labels,
                "bit_order": "c0_rightmost",
                "shots_returned": 128,
                "counts": counts,
            })
        self.assertAlmostEqual(energy_from_counts(terms, records), -3.0)

    def test_optimizer_cannot_leave_the_trial_state_family(self):
        ansatz = QuantumCircuit(1)
        ansatz.rz(Parameter("angle"), 0)
        result = vqe({"Z": 1.0}, ansatz, initial=[0.0])
        self.assertAlmostEqual(result.energy, 1.0)
        self.assertGreater(result.energy, -1.0)

    def test_caller_provided_hamiltonian_and_ansatz(self):
        terms = {"II": 0.2, "ZI": 0.3, "IY": -0.7}
        ansatz = QuantumCircuit(2)
        ansatz.x(1)
        ansatz.rx(Parameter("angle"), 0)

        result = vqe(terms, ansatz, initial=[0.0])
        self.assertTrue(result.converged)
        self.assertAlmostEqual(result.energy, -0.8, places=8)

        groups = measurement_groups(terms)
        self.assertEqual(groups, {"ZY": ["IY", "ZI"]})
        (circuit,) = measurement_circuits(ansatz.assign_parameters([-pi / 2]), groups)
        rotated = circuit.remove_final_measurements(inplace=False)
        self.assertAlmostEqual(Statevector(rotated).probabilities_dict()["10"], 1.0)

        record = {
            "basis": "ZY",
            "labels": groups["ZY"],
            "bit_order": "c0_rightmost",
            "shots_requested": 1024,
            "shots_returned": 64,
            "counts": {"10": 59, "11": 4, "00": 1},
        }
        self.assertAlmostEqual(energy_from_counts(terms, [record]), -0.703125)
        with self.assertRaisesRegex(ValueError, "actual shots"):
            energy_from_counts(terms, [{**record, "shots_returned": 1024}])


if __name__ == "__main__":
    unittest.main()

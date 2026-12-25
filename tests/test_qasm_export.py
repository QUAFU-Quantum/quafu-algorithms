"""Check the actual OpenQASM produced by public cloud calls without submitting tasks."""

from unittest import TestCase
from unittest.mock import patch

import numpy as np
from qiskit import QuantumCircuit, qasm2
from qiskit.circuit import Gate
from qiskit.circuit.library import PauliEvolutionGate, QFTGate
from qiskit.quantum_info import Operator, SparsePauliOp, Statevector

from quafu_algorithms import amplitude_estimation, deutsch, vqe
from quafu_algorithms.adapters.qiskit.circuits import measurement_request


class _Captured(Exception):
    """Stop at the transport boundary after the measurement requests are built."""


class _MatrixX(Gate):
    def to_matrix(self):
        return np.array([[0, 1], [1, 0]])


class QasmExportTests(TestCase):
    def _cloud_probability(self, function, *args, **kwargs):
        with patch("quafu_algorithms.execution.sampler.collect_measurements", side_effect=_Captured) as mock:
            with self.assertRaises(_Captured):
                function(*args, backend="Baihua", **kwargs)
        (request,) = mock.call_args.args[0]
        measured = qasm2.loads(request.qasm)
        state = Statevector(measured.remove_final_measurements(inplace=False))
        return float(state.probabilities([0])[1])

    def test_noncommuting_evolution_matches_simulation_in_all_three_apis(self):
        # H² = 4I, so exp(-i pi H / 2) = -I. A single product-formula step is not -I.
        hamiltonian = SparsePauliOp.from_list([("X", np.sqrt(3)), ("Z", 1)])
        gate = PauliEvolutionGate(hamiltonian, time=np.pi / 2)
        ansatz = QuantumCircuit(1)
        ansatz.h(0)
        ansatz.append(gate, [0])
        oracle = QuantumCircuit(2)
        oracle.append(gate, [0])
        prep = QuantumCircuit(1)
        prep.append(gate, [0])

        with self.subTest(api="vqe"):
            energy = vqe({"X": 1}, ansatz, max_rounds=0).energy
            self.assertAlmostEqual(energy, 1)
            p = self._cloud_probability(vqe, {"X": 1}, ansatz, max_rounds=0)
            self.assertAlmostEqual(1 - 2 * p, energy)
        with self.subTest(api="deutsch"):
            self.assertEqual(deutsch(oracle, seed=0).classification, "constant")
            self.assertAlmostEqual(self._cloud_probability(deutsch, oracle), 0)
        with self.subTest(api="amplitude_estimation"):
            options = dict(objective_qubit=0, powers=(0,))
            amplitude = amplitude_estimation(prep, seed=0, **options).amplitude
            self.assertEqual(amplitude, 0)
            self.assertAlmostEqual(self._cloud_probability(amplitude_estimation, prep, **options), amplitude)

    def test_nested_evolution_preserves_nontrivial_matrix_on_reversed_qubits(self):
        for width in (2, 4):
            with self.subTest(width=width):
                terms = [("X" * width, 0.4), ("Z" + "I" * (width - 1), 1)]
                gate = PauliEvolutionGate(SparsePauliOp.from_list(terms), time=np.pi / 2)
                layer = QuantumCircuit(width)
                layer.append(gate, range(width))
                circuit = QuantumCircuit(width, 1)
                circuit.append(layer.to_instruction(), list(reversed(range(width))))
                circuit.measure(1, 0)
                request = measurement_request(circuit, {1: 0}, normalize=True)
                parsed = qasm2.loads(request.qasm)
                expected = Operator(circuit.remove_final_measurements(inplace=False))
                actual = Operator(parsed.remove_final_measurements(inplace=False))
                self.assertTrue(expected.equiv(actual, atol=1e-10, rtol=0))

    def test_matrix_takes_precedence_over_missing_or_incorrect_definition(self):
        for definition in (None, QuantumCircuit(1)):
            with self.subTest(definition=definition):
                gate = _MatrixX("my_x", 1, [])
                gate.definition = definition
                layer = QuantumCircuit(1)
                layer.append(gate, [0])
                prep = QuantumCircuit(1)
                prep.append(layer.to_gate(), [0])
                p = self._cloud_probability(amplitude_estimation, prep, objective_qubit=0, powers=(0,))
                self.assertAlmostEqual(p, 1)

    def test_wide_matrix_gate_fails_before_allocation_or_submitting_any_group(self):
        prep = QuantumCircuit(5)
        grover = QuantumCircuit(5)
        grover.append(PauliEvolutionGate(SparsePauliOp(["XXXXX", "ZIIII"])), range(5))
        guard = patch.object(PauliEvolutionGate, "to_matrix", side_effect=AssertionError)
        transport = patch("quafu_algorithms.execution.sampler.collect_measurements", side_effect=_Captured)
        with guard as matrix, transport as submit:
            with self.assertRaisesRegex(ValueError, "PauliEvolution.*4"):
                amplitude_estimation(prep, grover, objective_qubit=0, powers=(0, 1), backend="Baihua")
        matrix.assert_not_called()
        submit.assert_not_called()

    def test_wide_composite_and_qft_still_export(self):
        layer = QuantumCircuit(6)
        layer.append(QFTGate(6), range(6))
        circuit = QuantumCircuit(6, 1)
        circuit.append(layer.to_gate(), range(6))
        circuit.measure(5, 0)
        request = measurement_request(circuit, {5: 0}, normalize=True)
        self.assertEqual(qasm2.loads(request.qasm).num_qubits, 6)

    def test_incorrect_synthesis_is_rejected_before_submission(self):
        prep = QuantumCircuit(1)
        prep.append(_MatrixX("my_x", 1, []), [0])
        synthesis = patch("quafu_algorithms.adapters.qiskit.circuits._lower_to_qasm2_basis", return_value=QuantumCircuit(1))
        transport = patch("quafu_algorithms.execution.sampler.collect_measurements", side_effect=_Captured)
        with synthesis, transport as submit:
            with self.assertRaisesRegex(ValueError, "my_x"):
                amplitude_estimation(prep, objective_qubit=0, backend="Baihua")
        submit.assert_not_called()

    def test_vqe_custom_x_preserves_h_then_z(self):
        gate = QuantumCircuit(1, name="x")
        gate.h(0)
        gate.z(0)
        ansatz = QuantumCircuit(1)
        ansatz.append(gate.to_gate(), [0])
        p = self._cloud_probability(vqe, {"Z": 1}, ansatz, max_rounds=0)
        self.assertAlmostEqual(1 - 2 * p, 0)
        self.assertEqual(ansatz.data[0].operation.name, "x")

    def test_deutsch_custom_cx_preserves_constant_oracle(self):
        gate = QuantumCircuit(2, name="cx")
        gate.x(1)
        gate.x(1)
        oracle = QuantumCircuit(2)
        oracle.append(gate.to_gate(), [0, 1])
        self.assertAlmostEqual(self._cloud_probability(deutsch, oracle), 0)

    def test_amplitude_estimation_preserves_direct_and_nested_x(self):
        gate = QuantumCircuit(1, name="x")
        gate.x(0)
        gate.x(0)
        layer = QuantumCircuit(1, name="layer")
        layer.append(gate.to_instruction(), [0])
        for operation in (gate.to_gate(), layer.to_instruction()):
            with self.subTest(operation=operation.name):
                prep = QuantumCircuit(1)
                prep.append(operation, [0])
                p = self._cloud_probability(amplitude_estimation, prep, objective_qubit=0, powers=(0,))
                self.assertAlmostEqual(p, 0)

    def test_conflict_survives_basis_lowering_with_reversed_qubits(self):
        gate = QuantumCircuit(2, name="cx")
        gate.x(0)
        circuit = QuantumCircuit(2, 2)
        circuit.append(gate.to_gate(), [1, 0])
        # RXX triggers the strict OpenQASM 2 fallback through the transpiler.
        circuit.rxx(0.4, 1, 0)
        circuit.measure([0, 1], [0, 1])
        request = measurement_request(circuit, {0: 0, 1: 1}, normalize=True)
        parsed = qasm2.loads(request.qasm)
        original = Operator(circuit.remove_final_measurements(inplace=False))
        self.assertTrue(original.equiv(Operator(parsed.remove_final_measurements(inplace=False))))

    def test_standard_and_distinctly_named_gates_keep_original_export(self):
        gate = QuantumCircuit(1, name="layer")
        gate.x(0)
        circuit = QuantumCircuit(2, 1)
        circuit.append(gate.to_gate(), [1])
        circuit.cx(1, 0)
        circuit.measure(0, 0)
        request = measurement_request(circuit, {0: 0}, normalize=True)
        self.assertEqual(request.qasm, qasm2.dumps(circuit))

    def test_opaque_gates_are_rejected_even_without_a_name_collision(self):
        for name in ("x", "my_x"):
            with self.subTest(name=name):
                circuit = QuantumCircuit(1, 1)
                circuit.append(Gate(name, 1, []), [0])
                circuit.measure(0, 0)
                with self.assertRaisesRegex(ValueError, "x.*definition"):
                    measurement_request(circuit, {0: 0}, normalize=True)

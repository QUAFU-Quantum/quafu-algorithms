"""Check the actual OpenQASM produced by public cloud calls without submitting tasks."""

from unittest import TestCase
from unittest.mock import patch

from qiskit import QuantumCircuit, qasm2
from qiskit.circuit import Gate
from qiskit.quantum_info import Operator, Statevector

from quafu_algorithms import amplitude_estimation, deutsch, vqe
from quafu_algorithms.adapters.qiskit.circuits import measurement_request


class _Captured(Exception):
    """Stop at the transport boundary after the measurement requests are built."""


class QasmExportTests(TestCase):
    def _cloud_probability(self, function, *args, **kwargs):
        with patch("quafu_algorithms.execution.sampler.collect_measurements", side_effect=_Captured) as mock:
            with self.assertRaises(_Captured):
                function(*args, backend="Baihua", **kwargs)
        (request,) = mock.call_args.args[0]
        measured = qasm2.loads(request.qasm)
        state = Statevector(measured.remove_final_measurements(inplace=False))
        return float(state.probabilities([0])[1])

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

    def test_opaque_collision_is_rejected_before_export(self):
        circuit = QuantumCircuit(1, 1)
        circuit.append(Gate("x", 1, []), [0])
        circuit.measure(0, 0)
        with self.assertRaisesRegex(ValueError, "x.*definition"):
            measurement_request(circuit, {0: 0}, normalize=True)

"""Check VQE's SDK-backed call, timeout, and recovery with test doubles."""

import sys
import unittest
from math import pi
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

from qiskit import QuantumCircuit, qasm2
from qiskit.circuit import Parameter
from qiskit.quantum_info import Statevector

import quafu_algorithms
from quafu_algorithms import VQEExecutionError, VQEResult, vqe
from quafu_algorithms.algorithms.vqe import _collect_baihua_energy
from quafu_algorithms.execution.sampler import normalize_measurements


HAMILTONIAN = {"I": 0.7, "X": 0.4, "Z": 0.3}
SDK_LOADER = "quafu_algorithms.execution.quafu._sdk"
JOB_ID = "test-baihua-job"


class SDKTimeout(Exception):
    def __init__(self, job_id):
        super().__init__(f"Task group {job_id} is still active")
        self.job_id = job_id


def rotation_ansatz():
    circuit = QuantumCircuit(1)
    circuit.ry(Parameter("angle"), 0)
    return circuit


def sdk_result(sequence, basis, counts, submitted_qasm=None, *, job_id=JOB_ID):
    return SimpleNamespace(
        seq=sequence,
        name=f"g{sequence:02d}-{basis}",
        task_id=f"{job_id}-{sequence}",
        status="Finished",
        backend="Baihua",
        bit_order="c0_rightmost",
        n_clbits=1,
        shots_requested=1024,
        shots_returned=sum(counts.values()),
        counts=counts,
        measurements=[{"virtual_qubit": 0, "cbit": 0, "physical_qubit": 7}],
        calibration_id="example-calibration",
        error=None,
        raw={"circuit": {"submitted": {"text": submitted_qasm}}},
    )


def submitted_qasm(basis, angle):
    circuit = QuantumCircuit(1, 1)
    circuit.ry(angle, 0)
    if basis == "X":
        circuit.h(0)
    circuit.measure(0, 0)
    return qasm2.dumps(circuit)


def mock_sdk(results, job_id=JOB_ID):
    job = SimpleNamespace(id=job_id, results=Mock(return_value=results))
    sdk = ModuleType("quafu")
    sdk.__version__ = "0.3.0"
    sdk.submit = Mock(return_value=job)
    sdk.job = Mock(return_value=job)
    sdk.Timeout = SDKTimeout
    return sdk, job


class VQEBackendTests(unittest.TestCase):
    def test_existing_job_lookup_is_not_a_public_vqe_function(self):
        self.assertNotIn("recover_vqe", quafu_algorithms.__all__)
        self.assertFalse(hasattr(quafu_algorithms, "recover_vqe"))

    def test_simulation_works_without_sdk(self):
        with patch.dict(sys.modules, {"quafu": None}):
            result = vqe(HAMILTONIAN, rotation_ansatz(), backend="simulator")

        self.assertIsInstance(result, VQEResult)
        self.assertTrue(result.converged)
        self.assertAlmostEqual(result.energy, 0.2, places=8)
        self.assertIsNone(result.record)

    def test_baihua_switch_uses_shared_input_and_actual_counts(self):
        ansatz = rotation_ansatz()
        ideal = vqe(HAMILTONIAN, ansatz, initial=[pi], max_rounds=0)
        results = [sdk_result(0, "X", {"0": 33, "1": 31}), sdk_result(1, "Z", {"0": 16, "1": 48})]
        sdk, job = mock_sdk(results)

        with patch(SDK_LOADER, return_value=sdk):
            sampled = vqe(
                HAMILTONIAN, ansatz, initial=ideal.theta, backend="Baihua", shots=1024,
                max_rounds=0, timeout=12,
            )

        self.assertEqual(sampled.theta, ideal.theta)
        self.assertAlmostEqual(ideal.energy, 0.4)
        self.assertAlmostEqual(sampled.energy, 0.5625)
        self.assertEqual(sampled.record["job_id"], job.id)
        self.assertEqual(sampled.record["shots_returned_total"], 128)
        self.assertEqual([group["counts"] for group in sampled.record["groups"]], [r.counts for r in results])
        self.assertEqual([group["task_id"] for group in sampled.record["groups"]], [r.task_id for r in results])

        sdk.submit.assert_called_once()
        job.results.assert_called_once_with(timeout=12)
        args, kwargs = sdk.submit.call_args
        self.assertEqual(kwargs["target"], "Baihua")
        self.assertEqual(kwargs["shots"], 1024)
        self.assertEqual(kwargs["compiler"], "qiskit")
        self.assertEqual([item["name"] for item in args[0]], ["g00-X", "g01-Z"])
        z_basis = QuantumCircuit(1)
        z_basis.x(0)
        x_basis = z_basis.copy()
        x_basis.h(0)
        for item, expected in zip(args[0], [x_basis, z_basis]):
            circuit = qasm2.loads(item["qasm"])
            self.assertEqual(circuit.num_parameters, 0)
            self.assertEqual(circuit.count_ops().get("measure"), 1)
            state = Statevector(circuit.remove_final_measurements(inplace=False))
            self.assertTrue(state.equiv(Statevector(expected)))

    def test_bad_arguments_fail_before_submission(self):
        cases = [
            {"backend": "unknown"},
            {"optimizer": "unsupported"},
            {"max_rounds": 1},
            {"initial": None},
            {"initial": [0.0, 0.0]},
            {"shots": 0},
            {"timeout": -1},
        ]
        sdk, _ = mock_sdk([])
        with patch(SDK_LOADER, return_value=sdk):
            for overrides in cases:
                options = {"initial": [0.0], "backend": "Baihua", "max_rounds": 0, **overrides}
                with self.subTest(options=options), self.assertRaises(ValueError):
                    vqe(HAMILTONIAN, rotation_ansatz(), **options)

        sdk.submit.assert_not_called()

    def test_baihua_rejects_direct_and_nested_delays_before_submission(self):
        with patch(SDK_LOADER, side_effect=AssertionError("Delay must fail before using the SDK")) as load_sdk:
            for unit in ("ns", "dt"):
                delayed = QuantumCircuit(1)
                delayed.delay(20, 0, unit=unit)
                nested = QuantumCircuit(1)
                nested.append(delayed.to_instruction(), [0])
                for ansatz in (delayed, nested):
                    with self.subTest(unit=unit, circuit=ansatz.name):
                        with self.assertRaisesRegex(ValueError, "Delay"):
                            vqe({"Z": 1.0}, ansatz, backend="Baihua", max_rounds=0)

        load_sdk.assert_not_called()

    def test_baihua_recovery_rejects_delays_before_lookup(self):
        ansatz = QuantumCircuit(1)
        ansatz.delay(20, 0, unit="ns")
        with patch(SDK_LOADER, side_effect=AssertionError("Delay must fail before using the SDK")) as load_sdk:
            with self.assertRaisesRegex(ValueError, "Delay"):
                _collect_baihua_energy({"Z": 1.0}, ansatz, job_id=JOB_ID)
        load_sdk.assert_not_called()

    def test_delay_keeps_local_energy_and_constant_baihua_energy(self):
        ansatz = QuantumCircuit(1)
        ansatz.x(0)
        ansatz.delay(20, 0, unit="ns")

        with patch(SDK_LOADER, side_effect=AssertionError("No measurement job should be needed")) as load_sdk:
            self.assertAlmostEqual(vqe({"Z": 1.0}, ansatz, max_rounds=0).energy, -1.0)
            self.assertEqual(vqe({"I": 1.5}, ansatz, backend="Baihua", max_rounds=0).energy, 1.5)
        load_sdk.assert_not_called()

    def test_timeout_keeps_sdk_exception_and_job_id(self):
        sdk, job = mock_sdk([])
        timeout = SDKTimeout(job.id)
        job.results.side_effect = timeout

        with patch(SDK_LOADER, return_value=sdk), self.assertRaises(SDKTimeout) as caught:
            vqe(HAMILTONIAN, rotation_ansatz(), initial=[0.0], backend="Baihua", max_rounds=0, timeout=3)

        self.assertIs(caught.exception, timeout)
        self.assertEqual(caught.exception.job_id, job.id)
        sdk.submit.assert_called_once()

    def test_constant_hamiltonian_does_not_need_the_sdk(self):
        with patch.dict(sys.modules, {"quafu": None}):
            result = vqe({"I": 1.5}, rotation_ansatz(), initial=[0.0], backend="Baihua", max_rounds=0)

        self.assertAlmostEqual(result.energy, 1.5)
        self.assertIsNone(result.record)

    def test_baihua_accepts_an_already_bound_ansatz(self):
        ansatz = rotation_ansatz().assign_parameters([0.0])
        sdk, _ = mock_sdk([sdk_result(0, "X", {"0": 32, "1": 32}), sdk_result(1, "Z", {"0": 64})])

        with patch(SDK_LOADER, return_value=sdk):
            result = vqe(HAMILTONIAN, ansatz, backend="Baihua", shots=1024, max_rounds=0)

        self.assertEqual(result.theta, ())
        self.assertAlmostEqual(result.energy, 1.0)
        sdk.submit.assert_called_once()

    def test_baihua_exports_strict_qasm_and_recovers_legacy_qelib_gate(self):
        ansatz = QuantumCircuit(2)
        ansatz.rxx(0.42, 0, 1)
        measured = QuantumCircuit(2, 2)
        measured.compose(ansatz, inplace=True)
        measured.measure([0, 1], [0, 1])
        legacy_qasm = qasm2.dumps(measured)
        with self.assertRaises(qasm2.QASM2ParseError):
            qasm2.loads(legacy_qasm)

        receipt = sdk_result(0, "ZZ", {"00": 64}, legacy_qasm)
        receipt.n_clbits = 2
        receipt.measurements.append({"virtual_qubit": 1, "physical_qubit": 8, "cbit": 1})
        sdk, job = mock_sdk([receipt])
        terms = {"ZZ": 1.0}
        with patch(SDK_LOADER, return_value=sdk):
            live = vqe(terms, ansatz, backend="Baihua", shots=1024, max_rounds=0)
            recovered = _collect_baihua_energy(terms, ansatz, job_id=job.id)
            swapped = QuantumCircuit(2, 2)
            swapped.compose(ansatz, inplace=True)
            swapped.measure([0, 1], [1, 0])
            receipt.raw["circuit"]["submitted"]["text"] = qasm2.dumps(swapped)
            with self.assertRaisesRegex(VQEExecutionError, "submitted QASM"):
                _collect_baihua_energy(terms, ansatz, job_id=job.id)

        submitted = qasm2.loads(sdk.submit.call_args.args[0][0]["qasm"])
        state = Statevector(submitted.remove_final_measurements(inplace=False))
        self.assertTrue(state.equiv(Statevector(ansatz)))
        self.assertEqual((live.energy, recovered.energy), (1.0, 1.0))
        sdk.submit.assert_called_once()
        self.assertEqual(job.results.call_count, 3)

    def test_bad_receipts_raise_with_recoverable_job_id(self):
        malformed_rows = [
            ("failed", {"status": "Failed", "counts": None}),
            ("sequence", {"seq": 1}),
            ("measurement mapping", {"measurements": [{"virtual_qubit": 1, "cbit": 0}]}),
            ("missing counts", {"counts": None}),
            ("inconsistent shot count", {"shots_returned": 1024}),
            ("bit order", {"bit_order": "unknown"}),
        ]
        cases = {"missing group": [sdk_result(0, "X", {"0": 64})]}
        for label, attributes in malformed_rows:
            first = sdk_result(0, "X", {"0": 64})
            vars(first).update(attributes)
            cases[label] = [first, sdk_result(1, "Z", {"0": 64})]

        for label, results in cases.items():
            sdk, job = mock_sdk(results)
            with self.subTest(case=label), patch(SDK_LOADER, return_value=sdk):
                with self.assertRaises(VQEExecutionError) as caught:
                    vqe(HAMILTONIAN, rotation_ansatz(), initial=[0.0], backend="Baihua", shots=1024, max_rounds=0)
                self.assertEqual(caught.exception.job_id, job.id)
                self.assertEqual(caught.exception.record["job_id"], job.id)

    def test_recover_existing_job_without_submitting_again(self):
        results = [
            sdk_result(0, "X", {"0": 32, "1": 32}, submitted_qasm("X", 0.0)),
            sdk_result(1, "Z", {"0": 64}, submitted_qasm("Z", 0.0)),
        ]
        sdk, job = mock_sdk(results)

        with patch(SDK_LOADER, return_value=sdk):
            recovered = _collect_baihua_energy(HAMILTONIAN, rotation_ansatz(), job_id=job.id, initial=[0.0], timeout=8)

        self.assertAlmostEqual(recovered.energy, 1.0)
        self.assertEqual(recovered.record["job_id"], job.id)
        self.assertEqual(recovered.record["shots_returned_total"], 128)
        sdk.job.assert_called_once_with(job.id)
        job.results.assert_called_once_with(timeout=8)
        sdk.submit.assert_not_called()

    def test_recovery_rejects_unverified_submitted_circuits(self):
        for submitted in (None, "invalid QASM", submitted_qasm("X", pi)):
            results = [
                sdk_result(0, "X", {"0": 32, "1": 32}, submitted),
                sdk_result(1, "Z", {"0": 64}, submitted_qasm("Z", 0.0)),
            ]
            sdk, job = mock_sdk(results)

            with self.subTest(submitted_qasm_present=submitted is not None), patch(SDK_LOADER, return_value=sdk):
                with self.assertRaises(VQEExecutionError) as caught:
                    _collect_baihua_energy(HAMILTONIAN, rotation_ansatz(), job_id=job.id, initial=[0.0])
                self.assertEqual(caught.exception.job_id, job.id)
                self.assertEqual(caught.exception.record["job_id"], job.id)
                sdk.job.assert_called_once_with(job.id)
                sdk.submit.assert_not_called()

    def test_recovery_uses_custom_gate_definitions_and_gate_order(self):
        def ansatz(*, reverse=False):
            x = QuantumCircuit(1, name="layer")
            x.rx(0.42, 0)
            h = QuantumCircuit(1, name="layer")
            h.h(0)
            circuit = QuantumCircuit(1)
            for subcircuit in ((h, x) if reverse else (x, h)):
                circuit.append(subcircuit.to_gate(), [0])
            return circuit

        original = ansatz()
        measured = QuantumCircuit(1, 1)
        measured.compose(original, inplace=True)
        measured.measure(0, 0)
        sdk, job = mock_sdk([sdk_result(0, "Z", {"0": 64}, qasm2.dumps(measured))])

        with patch(SDK_LOADER, return_value=sdk):
            recovered = _collect_baihua_energy({"Z": 1.0}, ansatz(), job_id=job.id)
            self.assertEqual(recovered.energy, 1.0)
            with self.assertRaisesRegex(VQEExecutionError, "submitted QASM"):
                _collect_baihua_energy({"Z": 1.0}, ansatz(reverse=True), job_id=job.id)

        sdk.submit.assert_not_called()

    def test_legacy_recovery_does_not_override_an_explicit_gate(self):
        ansatz = QuantumCircuit(2)
        ansatz.rxx(0.4, 0, 1)
        ansatz.rzz(0.6, 0, 1)
        # The genuine export also declares an equivalent RYY body using legacy gates.
        ansatz.ryy(0.5, 0, 1)
        measured = QuantumCircuit(2, 2)
        measured.compose(ansatz, inplace=True)
        measured.measure([0, 1], [0, 1])
        legacy = qasm2.dumps(measured)
        receipt = sdk_result(0, "ZZ", {"00": 64}, legacy)
        receipt.n_clbits = 2
        receipt.measurements.append({"virtual_qubit": 1, "physical_qubit": 8, "cbit": 1})
        sdk, job = mock_sdk([receipt])

        with patch(SDK_LOADER, return_value=sdk):
            result = _collect_baihua_energy({"ZZ": 1.0}, ansatz, job_id=job.id)
            self.assertEqual(result.energy, 1.0)
            direct = 'gate // Explicit definition\nrxx(a) q0,q1 { x q0; }'
            variants = (
                (direct, legacy),
                (direct + '\ngate layer(a) q0,q1 { rxx(a) q0,q1; }',
                 legacy.replace("rxx(0.4)", "layer(0.4)")),
                ('opaque rxx(a) q0,q1;', legacy),
            )
            for definition, program in variants:
                with self.subTest(definition=definition):
                    include = 'include "qelib1.inc";'
                    receipt.raw["circuit"]["submitted"]["text"] = program.replace(include, f"{include}\n{definition}")
                    with self.assertRaisesRegex(VQEExecutionError, "submitted QASM"):
                        _collect_baihua_energy({"ZZ": 1.0}, ansatz, job_id=job.id)

        sdk.submit.assert_not_called()


class SamplerTests(unittest.TestCase):
    def test_partial_measurements_follow_classical_bit_order(self):
        raw_measurements = [
            {"virtual_qubit": 2, "physical_qubit": 7, "cbit": 1},
            {"virtual_qubit": 5, "physical_qubit": 9, "cbit": 0},
        ]

        measurements = normalize_measurements(raw_measurements, {2: 1, 5: 0}, n_clbits=2)

        self.assertEqual(
            [(row["logical_qubit"], row["physical_qubit"], row["cbit"]) for row in measurements],
            [(5, 9, 0), (2, 7, 1)],
        )


if __name__ == "__main__":
    unittest.main()

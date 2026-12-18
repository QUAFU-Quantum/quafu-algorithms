"""Check shared sampling, circuit serialization, and receipt validation."""

import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from qiskit import QuantumCircuit, qasm2
from qiskit.circuit.library import StatePreparation
from qiskit.quantum_info import Statevector

from quafu_algorithms.adapters.qiskit.circuits import measurement_request
from quafu_algorithms.exceptions import AlgorithmExecutionError
from quafu_algorithms.execution.backends import run_counts
from quafu_algorithms.execution.quafu import collect_measurements


class SharedExecutionTests(unittest.TestCase):
    def setUp(self):
        self.partial = QuantumCircuit(3, 2, name="partial")
        self.partial.x(2)
        self.partial.measure(2, 0)
        self.partial.measure(0, 1)

    def test_partial_nonidentity_measurement_is_c0_rightmost(self):
        counts, record = run_counts([self.partial], shots=19, seed=3)
        self.assertEqual(counts, ({"01": 19},))
        self.assertIsNone(record)

    def test_multiple_circuits_preserve_order_and_validate_real_shots(self):
        second = self.partial.copy(name="second")
        groups = []
        for index, counts in enumerate(({"01": 15}, {"11": 7, "10": 1})):
            groups.append({
                "task_id": f"fake-job-{index}", "sequence": index, "name": ["partial", "second"][index],
                "status": "Finished", "backend": "Baihua", "counts": counts, "n_clbits": 2,
                "measurements": [{"virtual_qubit": 2, "cbit": 0}, {"virtual_qubit": 0, "cbit": 1}],
                "shots_requested": 16, "shots_returned": sum(counts.values()), "bit_order": "c0_rightmost",
            })
        record = {"job_id": "fake-job", "groups": groups}
        mock = Mock(return_value=(record, [None, None]))
        with patch("quafu_algorithms.execution.sampler.collect_measurements", mock):
            raw, received = run_counts([self.partial, second], backend="Baihua", shots=16)
            self.assertEqual(raw, ({"01": 15}, {"11": 7, "10": 1}))
            self.assertEqual(received["shots_returned_total"], 23)
            request = mock.call_args.args[0][0]
            self.assertEqual(request.expected_measurements, {2: 0, 0: 1})
            groups[1]["sequence"] = 0
            with self.assertRaises(AlgorithmExecutionError) as invalid:
                run_counts([self.partial, second], backend="Baihua", shots=16)
            self.assertEqual(invalid.exception.job_id, "fake-job")

    def test_midcircuit_gate_rejected_before_sdk_call(self):
        self.partial.x(1)
        with patch("quafu_algorithms.execution.backends.sample_quafu") as call:
            with self.assertRaisesRegex(ValueError, "final measurements"):
                run_counts([self.partial], backend="Baihua")
        call.assert_not_called()

    def test_ambiguous_backend_names_are_rejected_before_submission(self):
        with patch("quafu_algorithms.execution.backends.sample_quafu") as submit:
            for backend in ("Baihua ", " simulator", " all-race ", "all-redispatch ", "all-race"):
                with self.subTest(backend=backend), self.assertRaisesRegex(ValueError, "one fixed QUAFU backend"):
                    run_counts([self.partial], backend=backend)
        submit.assert_not_called()

    def test_bad_receipt_container_preserves_task_context(self):
        group = {
            "task_id": "fake-job-0", "sequence": 0, "name": "partial", "status": "Finished",
            "backend": "Baihua", "counts": {"01": 1}, "n_clbits": 2, "measurements": 42,
            "shots_requested": 1, "shots_returned": 1, "bit_order": "c0_rightmost",
        }
        record = {"job_id": "fake-job", "groups": [group]}
        with patch("quafu_algorithms.execution.sampler.collect_measurements", return_value=(record, [None])):
            with self.assertRaises(AlgorithmExecutionError) as invalid:
                run_counts([self.partial], backend="Baihua", shots=1)
            self.assertIs(invalid.exception.record, record)
            group["measurements"] = [{"virtual_qubit": 2, "cbit": 0}, {"virtual_qubit": 0, "cbit": 1}]
            group["shots_requested"] = True
            with self.assertRaisesRegex(AlgorithmExecutionError, "invalid number of requested shots"):
                run_counts([self.partial], backend="Baihua", shots=1)

    def test_wrong_or_missing_task_id_and_excess_shots_are_rejected(self):
        group = {
            "task_id": "fake-job-0", "sequence": 0, "name": "partial", "status": "Finished",
            "backend": "Baihua", "counts": {"01": 2}, "n_clbits": 2,
            "measurements": [{"virtual_qubit": 2, "cbit": 0}, {"virtual_qubit": 0, "cbit": 1}],
            "shots_requested": 1, "shots_returned": 2, "bit_order": "c0_rightmost",
        }
        record = {"job_id": "fake-job", "groups": [group]}
        with patch("quafu_algorithms.execution.sampler.collect_measurements", return_value=(record, [None])):
            for task_id in (None, "foreign-0", "fake-job-1"):
                group["task_id"] = task_id
                with self.subTest(task_id=task_id), self.assertRaisesRegex(AlgorithmExecutionError, "task ID"):
                    run_counts([self.partial], backend="Baihua", shots=1)
            group["task_id"] = "fake-job-0"
            with self.assertRaisesRegex(AlgorithmExecutionError, "more shots than requested"):
                run_counts([self.partial], backend="Baihua", shots=1)

    def test_sdk_parse_errors_keep_the_submitted_job_and_available_measurements(self):
        result = SimpleNamespace(
            task_id="fake-job-0", seq=0, name="partial", status="Finished", backend="Baihua",
            bit_order="c0_rightmost", n_clbits=2, shots_requested=1, shots_returned=1,
            counts={"01": 1}, measurements=[], calibration_id=None, error=None, raw={},
        )
        job = SimpleNamespace(id="fake-job", results=Mock())
        sdk = SimpleNamespace(submit=Mock(return_value=job), job=Mock(return_value=job),
                              __version__="0.3.0", Timeout=TimeoutError, QuafuError=RuntimeError)
        with patch("quafu_algorithms.execution.quafu._sdk", return_value=sdk):
            job.results.side_effect = AttributeError("malformed SDK result")
            with self.assertRaises(AlgorithmExecutionError) as failed:
                run_counts([self.partial], backend="Baihua", shots=1)
            self.assertEqual(failed.exception.job_id, "fake-job")
            self.assertIsInstance(failed.exception.__cause__, AttributeError)

            job.results.side_effect = None
            job.results.return_value = [result]
            for raw in ({"timeline": 42}, {"circuit": {"submitted": 42}}):
                result.raw = raw
                with self.subTest(raw=raw), self.assertRaises(AlgorithmExecutionError) as failed:
                    run_counts([self.partial], backend="Baihua", shots=1)
                self.assertEqual(failed.exception.job_id, "fake-job")
                self.assertEqual(failed.exception.record["groups"][0]["task_id"], "fake-job-0")

            sdk.job.side_effect = AttributeError("malformed lookup status")
            with self.assertRaises(AlgorithmExecutionError) as failed:
                collect_measurements([], backend="Baihua", shots=None, timeout=None,
                                     name="recovery", job_id="older-job")
            self.assertEqual(failed.exception.job_id, "older-job")

    def test_incompatible_quafu_import_explains_missing_sdk_api(self):
        with patch.dict(sys.modules, {"quafu": ModuleType("quafu")}):
            with self.assertRaisesRegex(ImportError, "quafu-sdk submit/job API"):
                run_counts([self.partial], backend="Baihua", shots=1)

    def test_openqasm_composite_state_preparation_preserves_probabilities(self):
        prepared = QuantumCircuit(2, 1)
        prepared.append(StatePreparation(np.sqrt([0.1, 0.2, 0.3, 0.4])), [0, 1])
        prepared.measure(1, 0)
        request = measurement_request(prepared, {1: 0}, normalize=True)
        parsed = qasm2.loads(request.qasm)
        self.assertEqual(parsed.find_bit(parsed.data[-1].qubits[0]).index, 1)
        original = Statevector.from_instruction(prepared.remove_final_measurements(inplace=False))
        lowered = Statevector.from_instruction(parsed.remove_final_measurements(inplace=False))
        np.testing.assert_allclose(original.probabilities(), lowered.probabilities(), atol=1e-12)

"""Check Deutsch truth tables, caller-supplied oracles, and mocked device counts."""

import unittest
from unittest.mock import patch

from qiskit import QuantumCircuit

from quafu_algorithms.algorithms.deutsch import deutsch


class DeutschTests(unittest.TestCase):
    def test_all_four_truth_tables(self):
        for f0, f1 in ((0, 0), (0, 1), (1, 0), (1, 1)):
            with self.subTest(f0=f0, f1=f1):
                result = deutsch(f0, f1, shots=32, seed=3)
                bit = f0 ^ f1
                self.assertEqual(result.classification, "balanced" if bit else "constant")
                self.assertEqual(result.counts, {str(bit): 32})
                self.assertEqual(result.shots, 32)

    def test_external_oracle_is_not_modified(self):
        oracle = QuantumCircuit(2, global_phase=0.37)
        oracle.x(1)
        oracle.barrier()
        oracle.cx(0, 1)
        self.assertEqual(deutsch(oracle, seed=2).classification, "balanced")
        self.assertEqual(oracle.num_clbits, 0)
        self.assertEqual(len(oracle.data), 3)
        self.assertAlmostEqual(oracle.global_phase, 0.37)

    def test_oracle_with_reversed_control_is_rejected_before_sampling(self):
        oracle = QuantumCircuit(2)
        oracle.cx(1, 0)
        with patch("quafu_algorithms.algorithms.deutsch.run_counts") as run:
            with self.assertRaisesRegex(ValueError, "Boolean XOR"):
                deutsch(oracle)
        run.assert_not_called()

    def test_composite_oracle_is_accepted_only_for_the_xor_map(self):
        for control, target in ((0, 1), (1, 0)):
            step = QuantumCircuit(2, global_phase=0.37)
            step.cx(control, target)
            step.barrier()
            oracle = QuantumCircuit(2)
            oracle.append(step.to_instruction(), [0, 1])
            with self.subTest(control=control):
                if control == 0:
                    self.assertEqual(deutsch(oracle, shots=32, seed=3).counts, {"1": 32})
                    self.assertEqual(len(oracle.data), 1)
                else:
                    with patch("quafu_algorithms.algorithms.deutsch.run_counts") as run:
                        with self.assertRaisesRegex(ValueError, "Boolean XOR"):
                            deutsch(oracle)
                    run.assert_not_called()

    def test_reset_inside_oracle_is_rejected_before_sampling(self):
        step = QuantumCircuit(2)
        step.cx(0, 1)
        step.reset(0)
        oracle = QuantumCircuit(2)
        oracle.append(step.to_instruction(), [0, 1])
        with patch("quafu_algorithms.algorithms.deutsch.run_counts") as run:
            with self.assertRaisesRegex(ValueError, "unitary gates"):
                deutsch(oracle)
        run.assert_not_called()

    def test_hardware_tie_is_inconclusive_using_actual_shots(self):
        sample = {"0": 27, "1": 27}
        record = {"job_id": "archived"}
        with patch("quafu_algorithms.algorithms.deutsch.run_counts", return_value=((sample,), record)) as run:
            result = deutsch(0, 1, backend="Baihua", shots=60)
        self.assertEqual(result.classification, "inconclusive")
        self.assertEqual(result.shots, 54)
        self.assertEqual(result.record["job_id"], "archived")
        self.assertEqual(run.call_args.kwargs["backend"], "Baihua")
        circuit = run.call_args.args[0][0]
        self.assertEqual(circuit.num_clbits, 1)
        self.assertEqual(circuit.find_bit(circuit.data[-1].qubits[0]).index, 0)

    def test_bad_input_is_rejected_before_execution(self):
        oracle = QuantumCircuit(2, 1)
        oracle.measure(0, 0)
        with self.assertRaises(ValueError):
            deutsch(oracle)
        with self.assertRaises(ValueError):
            deutsch(0, 2)

"""Check Born-machine fits, sampling order, and archived counts and TVD offline."""

import json
from dataclasses import asdict
from math import cos, prod, sin
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from scipy.optimize import OptimizeResult

from quafu_algorithms.algorithms.qcbm import QCBMModel, qcbm


class QCBMTests(TestCase):
    def test_invalid_training_and_sampling_options_stop_before_work(self):
        with patch("quafu_algorithms.algorithms.qcbm.run_counts") as submit:
            for rounds in (-1, 0, False, 2.5, 3):
                with self.subTest(rounds=rounds), self.assertRaisesRegex(ValueError, "max_rounds"):
                    qcbm(QCBMModel((0.1,)), mode="sample", backend="Baihua", max_rounds=rounds)
            submit.assert_not_called()
        with patch("quafu_algorithms.algorithms.qcbm.train_born_machine") as fit:
            for options in ({"shots": -1}, {"shots": 10}, {"timeout": -1}, {"seed": 42}):
                with self.subTest(options=options), self.assertRaisesRegex(ValueError, "sampling"):
                    qcbm([0.5, 0.5], mode="train", **options)
            fit.assert_not_called()

    def test_training_and_sampling_reproduce_two_station_example(self):
        target = (0.40, 0.10, 0.15, 0.35)
        fit = qcbm(target, mode="train")
        np.testing.assert_allclose(list(fit.probabilities.values()), target, atol=2e-6)
        model = QCBMModel(**json.loads(json.dumps(asdict(fit.model))))
        measured = qcbm(model, mode="sample", seed=7)
        self.assertEqual(measured.counts, qcbm(model, mode="sample", seed=7).counts)
        self.assertLess(measured.tvd, 0.04)
        self.assertEqual(measured.shots_returned, 1024)
        self.assertIsNone(measured.record)

    def test_archived_baihua_uses_actual_counts_and_canonical_order(self):
        model = QCBMModel((1.5707962986275992, 0.9272951840769272, 1.9823131417924693))
        counts = {"11": 326, "00": 409, "01": 98, "10": 191}
        history = {"job_id": "offline-qcbm-job"}
        with patch("quafu_algorithms.algorithms.qcbm.run_counts", return_value=((counts,), history)) as run:
            measured = qcbm(model, mode="sample", backend="Baihua", shots=2048)
        self.assertEqual(run.call_args.kwargs["backend"], "Baihua")
        self.assertEqual(run.call_args.kwargs["shots"], 2048)
        circuit = measured.circuit
        self.assertEqual(
            [(circuit.find_bit(item.qubits[0]).index, circuit.find_bit(item.clbits[0]).index)
             for item in circuit.data if item.operation.name == "measure"],
            [(0, 0), (1, 1)],
        )
        self.assertEqual(measured.record, history)
        self.assertEqual(measured.shots_returned, 1024)
        self.assertEqual(list(measured.counts), ["00", "01", "10", "11"])
        self.assertAlmostEqual(measured.tvd, 0.0365234, places=6)

    def test_three_qubit_distribution_and_validation(self):
        target = (0.03, 0.07, 0.09, 0.11, 0.10, 0.15, 0.18, 0.27)
        fit = qcbm(target, mode="train")
        self.assertEqual(fit.model.n_qubits, 3)
        np.testing.assert_allclose(list(fit.probabilities.values()), target, atol=2e-6)
        with self.assertRaises(ValueError):
            qcbm((0.25, 0.25, 0.5), mode="train")
        with self.assertRaises(ValueError):
            qcbm((0.1, 0.2), mode="train")
        with self.assertRaises(ValueError):
            qcbm((0.5, 0.5), mode="train", backend="Baihua")

    def test_sparse_target_accepts_an_accurate_boundary_fit(self):
        target = (1.0,) + (0.0,) * 15
        fit = qcbm(target, mode="train")
        np.testing.assert_allclose(list(fit.probabilities.values()), target, atol=1e-8, rtol=0)

    def test_dense_and_sparse_targets_at_line_search_precision(self):
        for target in ((0.4, 0.2, 0.2, 0.2), (0.0, 0.0, 0.6, 0.4)):
            with self.subTest(target=target):
                fit = qcbm(target, mode="train")
                probabilities = np.array(list(fit.probabilities.values()))
                self.assertLessEqual(np.abs(probabilities - target).sum(), 1e-7)
                self.assertAlmostEqual(fit.loss, -np.dot(target, np.log(probabilities.clip(1e-12, 1))))
                self.assertGreater(fit.evaluations, 0)

    def test_iteration_limit_is_not_a_line_search_failure(self):
        # The initial uniform model already matches this target to roundoff.
        failed = OptimizeResult(success=False, message="STOP: ITERATION LIMIT", status=1,
                                x=np.array([np.pi / 2]), fun=np.log(2), nfev=2)
        with patch("quafu_algorithms.implementations.qiskit.qcbm.minimize", return_value=failed):
            with self.assertRaisesRegex(RuntimeError, "ITERATION LIMIT"):
                qcbm((0.5, 0.5), mode="train", max_rounds=1)

    def test_abnormal_optimizer_without_an_accurate_fit_still_fails(self):
        failed = OptimizeResult(success=False, message="ABNORMAL: ", status=2, x=np.full(3, np.pi / 2),
                                fun=0.0, nfev=1)
        with patch("quafu_algorithms.implementations.qiskit.qcbm.minimize", return_value=failed):
            with self.assertRaisesRegex(RuntimeError, "ABNORMAL"):
                qcbm((1.0, 0.0, 0.0, 0.0), mode="train")

    def test_normalized_float32_probabilities_are_accepted(self):
        target = np.array([0.40, 0.10, 0.15, 0.35], dtype=np.float32)
        target /= target.sum()
        fit = qcbm(target, mode="train")
        np.testing.assert_allclose(list(fit.probabilities.values()), target, atol=2e-6, rtol=0)
        with self.assertRaisesRegex(ValueError, "sum to one"):
            qcbm(target * np.float32(0.99), mode="train")

    def test_large_finite_angles_preserve_each_conditional_rotation(self):
        cases = (
            (0.3, -1e308, 1e308),
            (0.3, 0.2, -0.1, 1.7e308, 1.7e308, -1.4e308, 0.7),
        )
        for angles in cases:
            model = QCBMModel(angles)
            with self.subTest(width=model.n_qubits):
                sample = qcbm(model, mode="sample", shots=32, seed=3)
                expected = []
                for bits in sample.probabilities:
                    factors = []
                    for depth, bit in enumerate(bits):
                        branch = (1 << depth) - 1 + int(bits[:depth] or "0", 2)
                        trig = sin if bit == "1" else cos
                        factors.append(trig(angles[branch] / 2) ** 2)
                    expected.append(prod(factors))
                np.testing.assert_allclose(list(sample.probabilities.values()), expected, atol=1e-14, rtol=0)
                self.assertEqual(sample.shots_returned, 32)

"""Check kernel overlaps against dense-matrix values and verify raw-count reduction."""

import unittest
from unittest.mock import patch

import numpy as np

from quafu_algorithms.algorithms.quantum_kernel import fidelity_kernel


def direct_state(samples, bandwidth):
    """Apply dense matrices to encode the same mathematical feature map."""
    h = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    mix = np.kron(h, h)
    phase_bits = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    parity = np.array([0, 1, 1, 0])
    scaled = bandwidth * np.asarray(samples)
    phase = np.exp(2j * (phase_bits @ scaled + np.prod(np.pi - scaled) * parity))
    layer = np.diag(phase) @ mix
    return (layer @ layer)[:, 0]


class FidelityKernelTests(unittest.TestCase):
    def test_exact_matches_direct_overlap_in_rectangular_shape(self):
        first = [[0.2, 0.4], [2.0, 0.5], [0.3, 1.2]]
        second = [[0.6, 0.3], [0.3, 1.2]]
        matrix = fidelity_kernel(first, second, bandwidth=0.5).kernel_matrix
        expected = [
            [abs(np.vdot(direct_state(x, 0.5), direct_state(y, 0.5))) ** 2 for y in second]
            for x in first
        ]

        self.assertEqual(matrix.shape, (3, 2))
        np.testing.assert_allclose(matrix, expected, atol=1e-12)

    def test_finite_local_self_gram_reuses_pairs_and_seed(self):
        samples = [[0.2, 0.4], [2.0, 0.5], [0.3, 1.2]]
        first = fidelity_kernel(samples, samples, shots=128, rng=np.random.default_rng(2))
        second = fidelity_kernel(samples, samples, shots=128, rng=np.random.default_rng(2))

        self.assertEqual(first.measured_pairs, ((0, 1), (0, 2), (1, 2)))
        self.assertIsNone(first.record)
        np.testing.assert_array_equal(first.kernel_matrix, second.kernel_matrix)
        np.testing.assert_array_equal(first.kernel_matrix, first.kernel_matrix.T)
        np.testing.assert_array_equal(np.diag(first.kernel_matrix), [1.0, 1.0, 1.0])

    def test_cloud_uses_actual_shots_and_returns_job_record(self):
        samples = [[0.2, 0.4], [2.0, 0.5]]
        expected_record = {"job_id": "kernel-example", "shots_returned_total": 12}
        with patch(
            "quafu_algorithms.algorithms.quantum_kernel.run_counts",
            return_value=(({"00": 3, "11": 9},), expected_record),
        ) as run:
            result = fidelity_kernel(samples, samples, backend="Baihua", shots=1024, timeout=0)

        self.assertIs(result.record, expected_record)
        self.assertEqual(result.measured_pairs, ((0, 1),))
        np.testing.assert_array_equal(result.kernel_matrix, [[1.0, 0.25], [0.25, 1.0]])
        (circuits,), options = run.call_args
        self.assertEqual(len(circuits), 1)
        self.assertEqual(circuits[0].count_ops().get("measure"), 2)
        self.assertEqual((options["backend"], options["shots"], options["timeout"]), ("Baihua", 1024, 0))

    def test_rejects_bad_inputs(self):
        valid = [[1, 2]]
        for samples, options in (
            ([[1, 2, 3]], {}),
            ([[1j, 2]], {}),
            (valid, {"bandwidth": 0}),
            (valid, {"shots": 0}),
            ([[1e308, 1e308]], {}),
        ):
            with self.subTest(samples=samples, options=options), self.assertRaises(ValueError):
                fidelity_kernel(samples, valid, **options)

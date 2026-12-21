"""Check Grover probabilities, threshold updates and task records using local fixtures."""

import unittest
from fractions import Fraction
from math import asin, sin
from unittest.mock import patch

import numpy as np
from qiskit import qasm2

from quafu_algorithms.algorithms.grover_adaptive import grover_adaptive_search
from quafu_algorithms.exceptions import AlgorithmExecutionError
from quafu_algorithms.execution.local import exact_probabilities
from quafu_algorithms.implementations.qiskit.grover_adaptive import grover_circuit


class GroverAdaptiveTests(unittest.TestCase):
    def test_oracle_amplifies_one_candidate_in_standard_bit_order(self):
        circuit = grover_circuit(4, [3], 2)
        reloaded = qasm2.loads(qasm2.dumps(circuit))
        probabilities = exact_probabilities(reloaded.remove_final_measurements(inplace=False))
        self.assertAlmostEqual(probabilities[3], sin(5 * asin(1 / 4)) ** 2)
        self.assertAlmostEqual(sum(probabilities), 1.0)

    def test_fixed_threshold_accepts_a_measured_improvement(self):
        result = grover_adaptive_search(
            [5, 4, 0, 3], threshold=1, iterations=1, max_rounds=1,
            shots=32, rng=np.random.default_rng(2),
        )
        self.assertEqual((result.index, result.score), (2, 0))
        self.assertEqual(result.thresholds, (1, 0))
        self.assertEqual(result.rounds[0].counts, {"10": 32})
        self.assertEqual(result.rounds[0].hit_rate, 1.0)
        self.assertIsNone(result.record)

    def test_adaptive_thresholds_use_observed_candidates_and_retain_all_jobs(self):
        responses = [
            (({"01": 5},), {"job_id": "first"}),
            (({"10": 4},), {"job_id": "second"}),
        ]
        with patch("quafu_algorithms.algorithms.grover_adaptive.run_counts", side_effect=responses) as run:
            result = grover_adaptive_search(
                [0, -1, -3, 1], threshold=1, iterations=0, max_failures=1,
                backend="Baihua", shots=8, rng=np.random.default_rng(7),
            )

        self.assertEqual(result.thresholds, (1, -1, -3))
        self.assertEqual([row.threshold for row in result.rounds], [1, -1])
        self.assertEqual([row.improved for row in result.rounds], [True, True])
        self.assertEqual([row.shots_returned for row in result.rounds], [5, 4])
        self.assertEqual([row.hits for row in result.rounds], [5, 4])
        self.assertEqual([record["job_id"] for record in result.record["rounds"]], ["first", "second"])
        self.assertEqual((result.index, result.score, result.stop_reason), (2, -3, "no_better_candidates"))
        self.assertEqual(run.call_count, 2)
        self.assertTrue(all(call.kwargs["backend"] == "Baihua" for call in run.call_args_list))

    def test_strict_threshold_ends_before_submission_without_a_candidate(self):
        with patch("quafu_algorithms.algorithms.grover_adaptive.run_counts") as run:
            result = grover_adaptive_search([0, -2], threshold=-2, shots=4, max_failures=1, backend="Baihua")
        run.assert_not_called()
        self.assertIsNone(result.index)
        self.assertIsNone(result.score)
        self.assertEqual(result.rounds, ())
        self.assertEqual(result.stop_reason, "no_better_candidates")

    def test_fixed_diagnostics_still_sample_with_no_better_candidate(self):
        result = grover_adaptive_search([0, -2], threshold=-2, shots=4, iterations=2, max_rounds=1)
        self.assertIsNone(result.index)
        self.assertEqual(len(result.rounds), 1)
        self.assertEqual(result.rounds[0].hits, 0)
        self.assertEqual(result.rounds[0].shots_returned, 4)

    def test_adjacent_large_integer_scores_do_not_merge(self):
        threshold = 2**53 + 1
        result = grover_adaptive_search(
            [2**53, threshold], threshold=threshold, iterations=0, max_rounds=1,
            shots=1024, rng=np.random.default_rng(2),
        )
        self.assertEqual(result.thresholds[0], threshold)
        self.assertEqual(result.rounds[0].hits, result.rounds[0].counts["0"])
        self.assertGreater(result.rounds[0].hits, 0)

    def test_masked_scores_fail_before_oracle_construction(self):
        scores = np.ma.array([1., 2., -999., 3.], mask=[False, False, True, False])
        with patch("quafu_algorithms.algorithms.grover_adaptive.grover_circuit") as build:
            with self.assertRaisesRegex(ValueError, "masked"):
                grover_adaptive_search(scores, threshold=0, iterations=1, max_rounds=1)
            build.assert_not_called()
        scores.mask = False
        result = grover_adaptive_search(scores, threshold=0, iterations=1, max_rounds=1,
                                        rng=np.random.default_rng(2), shots=8)
        self.assertEqual((result.index, result.score), (2, -999.))

    def test_distinct_rational_scores_retain_exact_order_and_repr(self):
        better = Fraction(2**53) + Fraction(1, 4)
        threshold = better + Fraction(1, 4)
        with patch("quafu_algorithms.algorithms.grover_adaptive.run_counts", return_value=(({"0": 8},), None)):
            result = grover_adaptive_search(
                [better, threshold], threshold=threshold, iterations=0, max_rounds=1, shots=8,
            )
        self.assertEqual(result.thresholds, (threshold, better))
        self.assertEqual(result.score, better)
        self.assertEqual(result.rounds[0].hits, 8)

    def test_cloud_failure_keeps_completed_rounds_and_current_job(self):
        first = {"job_id": "first"}
        failure = AlgorithmExecutionError("readout failed", {"job_id": "second"})
        with patch(
            "quafu_algorithms.algorithms.grover_adaptive.run_counts",
            side_effect=[(({"01": 5},), first), failure],
        ):
            with self.assertRaises(AlgorithmExecutionError) as caught:
                grover_adaptive_search(
                    [0, -1, -3, 1], threshold=1, iterations=0, backend="Baihua",
                    rng=np.random.default_rng(7),
                )
        self.assertIs(caught.exception, failure)
        self.assertEqual(caught.exception.job_id, "second")
        self.assertEqual(caught.exception.completed_records, (first,))
        self.assertEqual(caught.exception.completed_rounds[0].counts, {"01": 5})

    def test_iteration_window_grows_after_failed_rounds(self):
        with patch("quafu_algorithms.algorithms.grover_adaptive.run_counts", return_value=(({"0001": 8},), None)):
            result = grover_adaptive_search(
                list(range(16)), threshold=1, shots=8, max_failures=6, rng=np.random.default_rng(2),
            )
        self.assertEqual(result.rounds[0].iterations, 0)
        self.assertTrue(any(round_.iterations > 0 for round_ in result.rounds[1:]))
        self.assertEqual(result.stop_reason, "max_failures")

    def test_rejects_bad_inputs(self):
        for scores, options, error in (
            ([1, 2, 3], {}, ValueError),
            ([1, float("nan")], {}, ValueError),
            ([1, 2], {"threshold": float("inf")}, ValueError),
            ([1, 2], {"iterations": -1}, ValueError),
            ([1, 2], {"rng": 2}, TypeError),
        ):
            with self.subTest(scores=scores, options=options), self.assertRaises(error):
                grover_adaptive_search(scores, **options)

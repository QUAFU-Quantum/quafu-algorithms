"""Check QUBO energy and QAOA modes against fixed reference cases."""

import unittest
from fractions import Fraction
from math import pi
from unittest.mock import patch

import numpy as np

from quafu_algorithms.algorithms.qaoa import qaoa
from quafu_algorithms.exceptions import AlgorithmExecutionError
from quafu_algorithms.implementations.qiskit.qaoa import energy_vector, ising_terms, lower_tail_mean
from quafu_algorithms.problems import QUBOProblem


class QAOATests(unittest.TestCase):
    def setUp(self):
        self.ring = QUBOProblem.from_maxcut(4, [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 0, 1)])

    def test_single_edge_has_known_optimal_fixed_angles(self):
        edge = QUBOProblem.from_maxcut(2, [(0, 1, 1)])
        result = qaoa(edge, initial=[-pi/4, pi/8], max_rounds=0, shots=32, seed=0)
        self.assertAlmostEqual(result.value, -1.0)
        self.assertAlmostEqual(result.probability([1, 0]), 0.5)
        self.assertEqual(result.best_value, -1.0)
        self.assertEqual(set(result.counts), {"01", "10"})

    def test_constrained_mixer_preserves_cardinality(self):
        result = qaoa(self.ring, layers=2, initial=[0.5, 0.4, 0.7, 0.2], max_rounds=0,
                      cardinality=2, feasible_initial=[1, 1, 0, 0], shots=128, seed=0)
        self.assertTrue(all(string.count("1") == 2 for string in result.counts))
        self.assertAlmostEqual(result.feasible_rate, 1)
        self.assertAlmostEqual(sum(result.probability([int(i) for i in format(state, "04b")])
                                   for state in range(16) if format(state, "04b").count("1") == 2), 1)

    def test_warm_start_at_zero_cost_preserves_relaxed_distribution(self):
        edge = QUBOProblem.from_maxcut(2, [(0, 1, 1)])
        result = qaoa(edge, initial=[0, 0.91], warm_start=[0.75, 0.2], max_rounds=0, shots=64, seed=0)
        self.assertAlmostEqual(result.probability([1, 0]), 0.6)
        self.assertAlmostEqual(result.probability([0, 1]), 0.05)

    def test_low_precision_warm_starts_use_double_precision_rotations(self):
        for dtype in (np.float16, np.float32):
            with self.subTest(dtype=dtype):
                relaxed = np.array([0.35], dtype=dtype)
                result = qaoa(QUBOProblem(1, linear=(1,)), warm_start=relaxed, initial=(0, 0.3),
                              max_rounds=0, seed=4)
                self.assertAlmostEqual(result.value, float(relaxed[0]), places=13)

    def test_masked_angles_and_probabilities_fail_before_submission(self):
        values = np.ma.array([0.25, 0.5], mask=[False, True])
        for options in (dict(initial=values), dict(initial=(0, 0), warm_start=values)):
            with self.subTest(options=options), patch("quafu_algorithms.algorithms.qaoa.run_counts") as run:
                with self.assertRaisesRegex(ValueError, "masked"):
                    qaoa(QUBOProblem(2), backend="Baihua", max_rounds=0, **options)
                run.assert_not_called()
        values.mask = False
        result = qaoa(QUBOProblem(2), initial=values, warm_start=values, max_rounds=0, seed=0)
        self.assertEqual(result.theta, (0.25, 0.5))

    def test_narrow_layer_counts_use_the_full_angle_count_and_budget(self):
        problem = QUBOProblem(1)
        with self.assertRaisesRegex(ValueError, "gamma and beta"):
            qaoa(problem, layers=np.uint8(129), initial=[0.1, 0.1], max_rounds=0)
        with self.assertRaisesRegex(ValueError, "COBYLA"):
            qaoa(problem, layers=np.int8(64), max_rounds=128)
        result = qaoa(problem, layers=np.int8(64), initial=[0.1, 0.1] * 64, max_rounds=0, seed=0)
        self.assertEqual(result.layers, 64)

    def test_tiny_cvar_tail_cannot_select_infeasible_xy_roundoff(self):
        problem = QUBOProblem(3, linear=(1, 2, 3))
        for rounds in (0, 10):
            with self.subTest(rounds=rounds):
                result = qaoa(problem, layers=2, initial=(1, 0.73, 0.53, 0.44), max_rounds=rounds,
                              cardinality=2, cvar_fraction=1e-50, seed=0)
                self.assertEqual(result.cvar, 3)
                self.assertEqual(result.probability((0, 0, 0)), 0)
                feasible = [(1, 1, 0), (1, 0, 1), (0, 1, 1)]
                self.assertAlmostEqual(sum(result.probability(bits) for bits in feasible), 1)

    def test_cloud_cvar_keeps_infeasible_measurements(self):
        counts = {"000": 2, "011": 6}
        record = {"job_id": "fake", "groups": [{"task_id": "line", "counts": counts}]}
        with patch("quafu_algorithms.algorithms.qaoa.run_counts", return_value=((counts,), record)):
            result = qaoa(QUBOProblem(3, linear=(1, 2, 3)), cardinality=2, initial=(0, 0),
                          max_rounds=0, backend="Baihua", cvar_fraction=0.2, shots=8)
        self.assertEqual((result.value, result.cvar, result.feasible_rate), (2.25, 0, 0.75))
        self.assertEqual(result.counts, counts)
        self.assertEqual(result.best_value, 3)

    def test_cloud_rejects_unrepresentable_energies_before_submission(self):
        for terms in [(1e308, 1e308), (1e308, -1e308, -1e308)]:
            with self.subTest(terms=terms), patch("quafu_algorithms.algorithms.qaoa.run_counts") as run:
                with self.assertRaisesRegex(ValueError, "finite float range"):
                    qaoa(QUBOProblem(len(terms), linear=terms), initial=(0.4, 0.2),
                         max_rounds=0, backend="Baihua")
                run.assert_not_called()

    def test_cloud_scoring_overflow_keeps_receipt_and_cause(self):
        # All terms cancel down to 1e308 at 1111, but 0111 activates both positive terms.
        problem = QUBOProblem(4, quadratic=((0, 1, 1e308), (1, 2, 1e308), (0, 3, -1e308)))
        counts = {"0111": 8}
        record = {"job_id": "fake", "groups": [{"task_id": "line", "counts": counts}]}
        with patch("quafu_algorithms.algorithms.qaoa.run_counts", return_value=((counts,), record)) as run:
            with self.assertRaisesRegex(AlgorithmExecutionError, "finite float range") as failed:
                qaoa(problem, initial=(0.4, 0.2), max_rounds=0, backend="Baihua", shots=8)
            run.assert_called_once()
        self.assertEqual(failed.exception.job_id, "fake")
        self.assertIs(failed.exception.record, record)
        self.assertIsInstance(failed.exception.__cause__, ValueError)

    def test_integer_angle_dtypes_build_the_same_rotations_as_float(self):
        problem = QUBOProblem(1, linear=(1.,))
        for value, integer_dtype in ((64, np.int8), (2**62, np.int64)):
            with self.subTest(integer_dtype=integer_dtype):
                integer = qaoa(problem, initial=np.array([value, 1], dtype=integer_dtype), max_rounds=0, seed=0)
                floating = qaoa(problem, initial=(float(value), 1.), max_rounds=0, seed=0)
                self.assertEqual(integer.circuit, floating.circuit)
                self.assertEqual(integer.value, floating.value)
                self.assertEqual(integer.theta, floating.theta)

    def test_extreme_coefficients_use_finite_normalized_phases(self):
        problem = QUBOProblem(1, linear=(1e308,))
        result = qaoa(problem, initial=(2., .25), max_rounds=0, seed=0)
        self.assertEqual(result.circuit.data[1].operation.params, [-4.])
        self.assertTrue(np.isfinite(result.value))
        result = qaoa(problem, initial=(1e-308, .25), cost_scale=1e-308, max_rounds=0, seed=0)
        self.assertEqual(result.circuit.data[1].operation.params, [-1e308])
        tiny_problem = QUBOProblem(1, linear=(2e-20,))
        result = qaoa(tiny_problem, initial=(1e307, .25), cost_scale=1e303, max_rounds=0, seed=0)
        phase = float(-2 * Fraction(1e307) * Fraction(1e-20) / Fraction(1e303))
        self.assertEqual(result.circuit.data[1].operation.params, [phase])
        with patch("quafu_algorithms.algorithms.qaoa.run_counts") as run:
            with self.assertRaisesRegex(ValueError, "normalized QAOA cost phase must be finite"):
                qaoa(problem, initial=(1e308, .25), backend="Baihua", max_rounds=0)
            run.assert_not_called()

    def test_cvar_boundary_mass_and_optimizer_budget(self):
        self.assertAlmostEqual(lower_tail_mean(np.array([-4., -2., 0]), np.array([0.2, 0.5, 0.3]), 0.4), -3)
        start = qaoa(self.ring, initial=[0.2, 0.4], max_rounds=0, cvar_fraction=0.5, shots=64, seed=0)
        trained = qaoa(self.ring, initial=start.theta, max_rounds=40, cvar_fraction=0.5, shots=64, seed=0)
        self.assertLessEqual(trained.cvar, start.cvar)
        self.assertLessEqual(trained.evaluations, 40)

    def test_smallest_positive_tail_preserves_its_conditional_energy(self):
        fraction = np.nextafter(0., 1.)
        value = lower_tail_mean(np.array([.5, 2.]), np.array([.25, .75]), fraction)
        self.assertEqual(value, .5)

    def test_extreme_finite_cvar_stays_within_the_energy_range(self):
        limit = np.finfo(float).max
        with np.errstate(over="raise", invalid="raise"):
            for offset in (-limit, limit):
                result = qaoa(QUBOProblem(4, offset=offset), initial=(0, 0), max_rounds=0,
                              seed=0, shots=16, cvar_fraction=0.5)
                self.assertEqual((result.value, result.cvar), (offset, offset))
            # Simulated probabilities may sum to slightly less than one.
            energies = np.array([-limit] * 9 + [limit] * 7)
            weights = np.full(16, 0.06249999999999996)
            self.assertAlmostEqual(lower_tail_mean(energies, weights, 0.5) / limit, -1.)
            self.assertEqual(lower_tail_mean(np.array([1e-40, limit]), np.array([0.5, 0.5]), 0.25), 1e-40)

    def test_qubo_and_ising_objectives_agree_up_to_constant(self):
        problem = QUBOProblem(3, [(0, 1, 3), (2, 1, -7), (2, 2, 1)], [(0, 2)], 5)
        fields, couplings = ising_terms(problem)
        spin_costs = []
        for state in range(8):
            spins = [1 - 2 * ((state >> q) & 1) for q in range(3)]
            spin_costs.append(fields @ spins + sum(w * spins[i] * spins[j] for i, j, w in couplings))
        difference = energy_vector(problem) - spin_costs
        np.testing.assert_allclose(difference, [difference[0]] * 8)

    def test_sdk_compatible_dense_linear_vector(self):
        problem = QUBOProblem(2, [(0, 1, 1)], [-4, 2], 1.5)
        self.assertEqual(problem.energy([1, 0]), -2.5)
        self.assertEqual(problem.energy([1, 1]), 0.5)
        self.assertEqual(QUBOProblem.from_maxcut(2, [(1, 1, 2)]).energy([0, 1]), 0)
        with self.assertRaises(ValueError):
            QUBOProblem.from_maxcut(2, [(7, 7, float("nan"))])

    def test_qubo_mapping_preserves_coefficients_and_variable_order(self):
        expected = QUBOProblem(2, linear=[-5, 0])
        for linear in ({0: -5, 1: 0}, {1: 0, 0: -5}, {0: -5}, [(0, -5)], {0: -5}.items()):
            with self.subTest(linear=linear):
                problem = QUBOProblem(2, linear=linear)
                self.assertEqual(problem, expected)
                result = qaoa(problem, initial=(0, 0), max_rounds=0, shots=128, seed=5)
                self.assertEqual(result.best_value, -5)
                self.assertAlmostEqual(result.value, -2.5, places=12)

    def test_qubo_quadratic_mapping_combines_transposed_and_diagonal_terms(self):
        problem = QUBOProblem(2, linear={0: -5}, quadratic={(1, 0): 2, (0, 1): 1, (1, 1): 3})
        self.assertEqual(problem, QUBOProblem(2, linear=[-5, 3], quadratic=[(0, 1, 3)]))
        np.testing.assert_array_equal(energy_vector(problem), [0, -5, 3, 1])
        for invalid in ({1: 4}, {(0, 1, 2): 4}, {(0, 2): 1}, {(1, 1): np.nan}):
            with self.subTest(quadratic=invalid), self.assertRaises(ValueError):
                QUBOProblem(2, quadratic=invalid)

    def test_qubo_rejects_unordered_vectors(self):
        with self.assertRaises(ValueError):
            QUBOProblem(2, linear={-5, 0})
        problem = QUBOProblem(2, linear=[-5, 0])
        result = qaoa(problem, initial=(0, 0), max_rounds=0, seed=1)
        for values in ({0, 1}, {0: 1, 1: 0}):
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    problem.energy(values)
                with self.assertRaises(ValueError):
                    result.probability(values)
                with self.assertRaises(ValueError), patch("quafu_algorithms.algorithms.qaoa.run_counts") as run:
                    qaoa(problem, initial=(0, 0), max_rounds=0, cardinality=1,
                         feasible_initial=values, backend="Baihua")
                run.assert_not_called()

    def test_feasible_rate_uses_integer_returned_shots(self):
        # Adding the rounded fractions for these 15 shots previously exceeded one.
        counts = dict(zip((format(i, "04b") for i in range(10)), (3, 2, 2, 1, 1, 1, 2, 1, 1, 1)))
        record = {"job_id": "fake", "groups": [{"task_id": "line"}]}
        for cardinality, feasible in ((None, 15), (1, 6), (4, 0)):
            with self.subTest(cardinality=cardinality), patch(
                "quafu_algorithms.algorithms.qaoa.run_counts", return_value=((counts,), record)
            ):
                result = qaoa(self.ring, initial=(0, 0), max_rounds=0, backend="Baihua",
                              cardinality=cardinality, shots=16)
                self.assertEqual(result.feasible_rate, feasible / 15)

    def test_narrow_binary_arrays_do_not_round_qubo_coefficients(self):
        for problem in (QUBOProblem(2, linear=(2049, -2048)),
                        QUBOProblem(2, linear=(0, -2048), quadratic=((0, 1, 2049),))):
            with self.subTest(problem=problem):
                self.assertEqual(problem.energy(np.ones(2, dtype=np.float16)), 1.0)
                self.assertEqual(problem.energy(np.array([0, 1], dtype=np.float16)), -2048.0)

    def test_sampled_minimum_is_invariant_to_large_offsets(self):
        for offset in (0, 1e16, -1e16):
            with self.subTest(offset=offset):
                problem = QUBOProblem(2, linear=(-1, 2), offset=offset)
                result = qaoa(problem, initial=(0, 0), max_rounds=0, seed=0, shots=16)
                self.assertIn("01", result.counts)
                self.assertEqual(result.best_solution, (1, 0))
                self.assertEqual(result.best_value, problem.energy((1, 0)))

    def test_cloud_sample_ranking_preserves_quadratic_terms_and_feasibility(self):
        problem = QUBOProblem(3, quadratic=((0, 1, -0.25), (0, 2, -0.5)), offset=1e16)
        counts = {"011": 1, "101": 3, "111": 4}
        record = {"job_id": "fake", "groups": [{"task_id": "line"}]}
        with patch("quafu_algorithms.algorithms.qaoa.run_counts", return_value=((counts,), record)):
            result = qaoa(problem, initial=(0, 0), cardinality=2, max_rounds=0, backend="Baihua", shots=8)
        self.assertEqual(result.best_solution, (1, 0, 1))
        self.assertEqual(result.feasible_rate, 0.5)

    def test_state_energy_keeps_small_term_after_cancellation(self):
        problem = QUBOProblem(2, linear=(1., -1e16), offset=1e16)
        result = qaoa(problem, initial=(0., 0.), cardinality=2, max_rounds=0, shots=8, seed=0)
        self.assertEqual(result.counts, {"11": 8})
        self.assertEqual(result.value, problem.energy((1, 1)))
        self.assertEqual(result.value, result.cvar)
        self.assertEqual(result.value, result.best_value)

    def test_state_energy_keeps_small_term_after_nested_cancellation(self):
        for medium, large in ((1e18, 1e24), (1e100, 1e200)):
            with self.subTest(large=large):
                problem = QUBOProblem(4, linear=(medium, 1., -medium, -large), offset=large)
                energies = energy_vector(problem)
                for state, energy in enumerate(energies):
                    bits = tuple(state >> i & 1 for i in range(4))
                    self.assertEqual(energy, problem.energy(bits))
                result = qaoa(problem, initial=(0., 0.), cardinality=4, max_rounds=0, shots=8, seed=0)
                self.assertEqual(result.counts, {"1111": 8})
                self.assertEqual(result.value, 1.)
                self.assertEqual(result.value, result.cvar)
                self.assertEqual(result.value, result.best_value)

    def test_local_mean_keeps_original_offset_and_quadratic_term_after_cancellation(self):
        problem = QUBOProblem(3, quadratic=((0, 2, 2.),), linear=(1e16, -1e16, 0.), offset=1.)
        result = qaoa(problem, initial=(0., 0.), max_rounds=0, shots=8, seed=0)
        # The zero-angle circuit is uniform. The linear terms cancel and the
        # two selected variables are jointly one with probability 1/4.
        self.assertEqual(result.value, 1.5)
        self.assertEqual(result.cvar, result.value)

    def test_cloud_mean_keeps_small_terms_under_uneven_returned_counts(self):
        problem = QUBOProblem(2, quadratic=((0, 1, 2.),), linear=(1e16, -1e16), offset=1.)
        counts = {"00": 4, "01": 2, "10": 2, "11": 1}
        record = {"job_id": "fake", "groups": [{"task_id": "line"}]}
        with patch("quafu_algorithms.algorithms.qaoa.run_counts", return_value=((counts,), record)):
            result = qaoa(problem, initial=(0., 0.), backend="Baihua", max_rounds=0, shots=16)
        self.assertEqual(result.value, 1 + 2 / 9)
        self.assertEqual(result.cvar, result.value)
        self.assertEqual(result.counts, counts)

    def test_qubo_combines_duplicate_terms_without_losing_small_residuals(self):
        problem = QUBOProblem(
            2,
            linear=((0, 1e16), (0, 1.), (0, -1e16)),
            quadratic=((0, 1, 1e16), (1, 0, 2.), (0, 1, -1e16)),
        )
        self.assertEqual(problem.linear, ((0, 1.),))
        self.assertEqual(problem.quadratic, ((0, 1, 2.),))
        self.assertEqual(problem.energy((1, 1)), 3.)

    def test_fixed_cloud_estimates_use_returned_counts(self):
        edge = QUBOProblem.from_maxcut(2, [(0, 1, 2)])
        with patch("quafu_algorithms.algorithms.qaoa.run_counts",
                   return_value=(({"01": 3, "00": 1},), {"job_id": "fake", "groups": [{"task_id": "line"}]})) as run:
            result = qaoa(edge, initial=[0, 0], max_rounds=0, shots=20, backend="Baihua")
        self.assertEqual(result.value, -1.5)
        self.assertEqual(result.record["task_id"], "line")
        self.assertEqual(run.call_args.args[0][0].num_clbits, 2)
        with self.assertRaises(ValueError):
            result.probability([0, 1])

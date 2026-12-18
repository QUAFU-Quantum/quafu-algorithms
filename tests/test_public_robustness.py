"""Exercise all nine public entry points with inputs outside the page examples."""

from itertools import combinations
from math import hypot, pi
from unittest import TestCase

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter

from quafu_algorithms import (
    QCBMModel,
    QUBOProblem,
    amplitude_estimation,
    deutsch,
    estimate_amplitude,
    fidelity_kernel,
    grover_adaptive_search,
    qaoa,
    qcbm,
    qrng,
    vqc,
    vqe,
)


class PublicInputRobustnessTests(TestCase):
    def test_vqe_custom_observable_constant_and_invalid_width(self):
        angle = Parameter("angle")
        ansatz = QuantumCircuit(1)
        ansatz.ry(angle, 0)
        terms = {"I": 0.5, "X": 2.0, "Z": 3.0}
        optimized = vqe(terms, ansatz, initial=(2.0,))

        # A real Ry state can reach the lower eigenvalue of this 2-by-2 observable.
        self.assertAlmostEqual(optimized.energy, 0.5 - hypot(2, 3), places=7)
        self.assertEqual(vqe({"I": -4.0}, ansatz, initial=(0,), max_rounds=0).energy, -4.0)
        with self.assertRaisesRegex(ValueError, "width|qubit"):
            vqe({"IZ": 1.0}, ansatz)

    def test_qaoa_constrained_facility_pair_empty_set_and_conflicting_mixers(self):
        costs = [9, 3, 7]
        pair_adjustment = {(0, 2): -5}
        problem = QUBOProblem(3, linear=costs, quadratic=[(0, 2, -5)])
        reference, best_pair = min(
            (costs[i] + costs[j] + pair_adjustment.get((i, j), 0), (i, j))
            for i, j in combinations(range(3), 2)
        )
        found = qaoa(problem, cardinality=2, shots=512, seed=19)

        self.assertEqual(found.best_solution, tuple(int(i in best_pair) for i in range(3)))
        self.assertEqual(found.best_value, reference)
        self.assertEqual(found.feasible_rate, 1.0)
        empty = qaoa(problem, cardinality=0, initial=(0, 0), max_rounds=0, shots=1)
        self.assertEqual((empty.best_solution, empty.best_value), ((0, 0, 0), 0.0))
        with self.assertRaisesRegex(ValueError, "warm_start"):
            qaoa(problem, cardinality=2, warm_start=(0.1, 0.4, 0.5))

    def test_qrng_bit_order_single_shot_and_invalid_histogram(self):
        replay = qrng(3, backend="replay", counts={"001": 4, "100": 2, "010": 1})
        self.assertEqual(replay.shots, 7)
        self.assertEqual(replay.ones, (4 / 7, 1 / 7, 2 / 7))

        single = qrng(1, shots=1, seed=29)
        self.assertEqual(sum(single.counts.values()), 1)
        self.assertIn(single.ones[0], (0.0, 1.0))
        with self.assertRaisesRegex(ValueError, "bit|width"):
            qrng(3, backend="replay", counts={"0101": 1})

    def test_grover_custom_scores_strict_threshold_and_invalid_domain_size(self):
        scores = (14, 7, -4, 12)
        result = grover_adaptive_search(
            scores, threshold=0, iterations=1, max_rounds=1, shots=16, rng=np.random.default_rng(31),
        )
        self.assertEqual((result.index, result.score), (2, -4))
        self.assertEqual(result.rounds[0].counts, {"10": 16})

        exhausted = grover_adaptive_search(scores, threshold=-4, rng=np.random.default_rng(31))
        self.assertEqual(exhausted.stop_reason, "no_better_candidates")
        self.assertEqual(exhausted.rounds, ())
        with self.assertRaisesRegex(ValueError, r"length 2\*\*n"):
            grover_adaptive_search((1, 2, 3))

    def test_kernel_two_new_features_diagonal_and_invalid_encoded_angle(self):
        # For bandwidth=1, both points null the ZZ phase because the second
        # feature is pi. The first RZ angle differs by pi/2, giving overlap 1/2.
        rows = [(0, pi), (pi / 4, pi)]
        result = fidelity_kernel(rows, rows)
        np.testing.assert_allclose(result.kernel_matrix, [[1, 0.5], [0.5, 1]], atol=1e-12, rtol=0)
        identity = fidelity_kernel(rows[:1], rows[:1], shots=1)
        np.testing.assert_array_equal(identity.kernel_matrix, [[1.0]])
        with self.assertRaisesRegex(ValueError, "phase angles"):
            fidelity_kernel([[1e308, 1e308]], rows, bandwidth=2)

    def test_amplitude_estimation_likelihood_endpoint_and_missing_operator(self):
        # For a=1/4, theta=pi/6. The predicted probabilities at m=0 and
        # m=1 are 1/4 and 1, so these integer frequencies share that maximum.
        estimate = estimate_amplitude((0, 1), (4, 19), (16, 19), grid_size=129)
        self.assertAlmostEqual(estimate, 0.25, places=7)

        prep = QuantumCircuit(2)
        prep.x(1)
        result = amplitude_estimation(prep, objective_qubit=1, shots=1)
        self.assertEqual(result.amplitude, 1.0)
        self.assertEqual(result.hits, (1,))
        with self.assertRaisesRegex(ValueError, "grover_operator"):
            amplitude_estimation(prep, objective_qubit=1, powers=(0, 2))

    def test_vqc_new_training_set_zero_steps_and_invalid_feature(self):
        rows = [((0.05,), 0), ((0.25,), 0), ((0.75,), 1), ((0.95,), 1)]
        trained = vqc(rows, mode="train", initial=(0.4,))

        self.assertLess(trained.loss, trained.initial_loss)
        self.assertEqual(vqc((0.12,), mode="predict", model=trained.model).label, 0)
        self.assertEqual(vqc((0.88,), mode="predict", model=trained.model).label, 1)
        unchanged = vqc(rows, mode="train", initial=(0.4,), steps=0)
        self.assertEqual(unchanged.model.theta, (0.4,))
        self.assertEqual(unchanged.loss, unchanged.initial_loss)
        with self.assertRaisesRegex(ValueError, "features|finite"):
            vqc((float("nan"),), mode="predict", model=trained.model)
        with self.assertRaisesRegex(ValueError, "ordered sequence"):
            vqc({0.2: 0.7}, mode="predict", model=trained.model)

    def test_qcbm_single_qubit_fit_point_mass_and_unnormalized_distribution(self):
        fit = qcbm((0.7, 0.3), mode="train")
        np.testing.assert_allclose(list(fit.probabilities.values()), [0.7, 0.3], atol=1e-6, rtol=0)

        point = qcbm(QCBMModel((pi,)), mode="sample", shots=1)
        self.assertEqual(point.counts, {"0": 0, "1": 1})
        self.assertAlmostEqual(point.tvd, 0.0)
        with self.assertRaisesRegex(ValueError, "sum to one"):
            qcbm((0.7, 0.2), mode="train")
        with self.assertRaisesRegex(ValueError, "ordered sequence"):
            qcbm({0.7, 0.3}, mode="train")

    def test_deutsch_new_oracle_one_shot_and_invalid_oracle(self):
        # Conjugating CZ on the target gives the XOR oracle without a CX gate.
        oracle = QuantumCircuit(2)
        oracle.h(1)
        oracle.cz(0, 1)
        oracle.h(1)
        outcome = deutsch(oracle, shots=1, seed=37)
        self.assertEqual((outcome.classification, outcome.counts), ("balanced", {"1": 1}))
        self.assertEqual(deutsch(1, 1, shots=1).counts, {"0": 1})
        oracle.z(0)
        with self.assertRaisesRegex(ValueError, "Boolean XOR"):
            deutsch(oracle)

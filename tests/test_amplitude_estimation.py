"""Check amplitude fits, flag measurement, confidence intervals, and offline count fixtures."""

import unittest
from fractions import Fraction
from math import asin, exp, sqrt
from pathlib import Path
from runpy import run_path
from unittest.mock import patch

from qiskit import QuantumCircuit
from scipy.stats import chi2

from quafu_algorithms import AlgorithmExecutionError
from quafu_algorithms.algorithms.amplitude_estimation import amplitude_estimation, estimate_amplitude


class OptionPayoffExampleTests(unittest.TestCase):
    def setUp(self):
        example = Path(__file__).resolve().parents[1] / "examples" / "amplitude_estimation"
        self.decode_payoff = run_path(str(example / "run_amplitude_estimation.py"))["decode_payoff"]

    def test_option_payoff_skips_conversion_outside_the_encoding_range(self):
        with self.assertRaisesRegex(ValueError, r"0\.70000.*\[0\.43766, 0\.56234\].*conversion skipped"):
            self.decode_payoff(probability=0.7, scale=0.125, payoff_max=2.0)

    def test_option_payoff_at_midpoint_is_half_the_maximum(self):
        payoff_max = 0.9173707280959595
        decoded = self.decode_payoff(probability=0.5, scale=0.125, payoff_max=payoff_max)
        self.assertAlmostEqual(decoded, payoff_max / 2)


class AmplitudeEstimationTests(unittest.TestCase):
    def test_fit_requires_ordered_observations(self):
        # At a=1/4 the power-1 experiment succeeds with certainty.
        self.assertAlmostEqual(estimate_amplitude(iter([1, 0]), [100, 25], [100, 100]), 0.25)
        for column in ("powers", "hits", "shots"):
            for bad in ({1, 0}, {0: 1, 1: 0}, frozenset((0, 1)), bytes([1, 0]), bytearray([1, 0])):
                kwargs = dict(powers=[1, 0], hits=[100, 25], shots=[100, 100])
                kwargs[column] = bad
                with self.subTest(column=column, bad=bad), self.assertRaisesRegex(ValueError, column):
                    estimate_amplitude(**kwargs)

    def test_reject_unordered_powers_before_submission(self):
        circuit = QuantumCircuit(1)
        with patch("quafu_algorithms.algorithms.amplitude_estimation.run_counts") as submit:
            for powers in ({0, 1}, {0: 1, 1: 0}, bytes([1, 0])):
                with self.subTest(powers=powers), self.assertRaisesRegex(ValueError, "powers"):
                    amplitude_estimation(circuit, circuit, objective_qubit=0, powers=powers, backend="Baihua")
            submit.assert_not_called()

    def test_direct_measurement_fit_and_exact_endpoints(self):
        self.assertEqual(estimate_amplitude([0, 0], [3, 9], [10, 10]), 0.6)
        self.assertEqual(estimate_amplitude([0, 1], [0, 0], [10, 10]), 0.0)
        self.assertEqual(estimate_amplitude([0, 1], [10, 10], [10, 10]), 1.0)

    def test_historical_baihua_fit(self):
        estimate = estimate_amplitude([0, 1, 2], [473, 458, 480], [1024] * 3)
        self.assertAlmostEqual(estimate, 0.49897, places=5)

    def test_deviance_measures_mismatch_without_rejecting_returned_counts(self):
        prepare = QuantumCircuit(1)
        samples = tuple({"0": 1024 - count, "1": count} for count in (473, 458, 480))
        with patch(
            "quafu_algorithms.algorithms.amplitude_estimation.run_counts", return_value=(samples, None)
        ):
            result = amplitude_estimation(prepare, prepare, objective_qubit=0)
        self.assertAlmostEqual(result.amplitude, 0.49897, places=5)
        self.assertAlmostEqual(result.binomial_deviance, 21.21, delta=0.02)

    def test_refines_all_likelihood_peaks_even_with_the_smallest_grid(self):
        estimate = estimate_amplitude(
            (0, 1, 2, 19), (745, 187, 138, 374), (990, 237, 827, 613), grid_size=313,
        )
        self.assertAlmostEqual(estimate, 0.417528992, places=7)

    def test_sampled_amplification_measures_the_selected_qubit(self):
        theta = asin(sqrt(0.2))
        prepare = QuantumCircuit(2)
        prepare.x(0)
        prepare.ry(2 * theta, 1)
        prepare.barrier()
        amplify = QuantumCircuit(2)
        amplify.barrier()
        amplify.ry(4 * theta, 1)
        result = amplitude_estimation(prepare, amplify, objective_qubit=1, shots=4096, seed=3)
        self.assertEqual(result.powers, (0, 1, 2))
        self.assertEqual(result.shots, (4096, 4096, 4096))
        self.assertAlmostEqual(result.amplitude, 0.2, delta=0.01)
        self.assertIsNone(result.record)
        self.assertEqual(prepare.num_clbits, 0)
        self.assertEqual(amplify.num_clbits, 0)
        self.assertEqual(prepare.count_ops()["barrier"], 1)
        self.assertEqual(amplify.count_ops()["barrier"], 1)

    def test_omitting_grover_operator_defaults_to_direct_measurement(self):
        prepare = QuantumCircuit(1)
        prepare.x(0)
        result = amplitude_estimation(prepare, objective_qubit=0, shots=20)
        self.assertEqual(result.powers, (0,))
        self.assertEqual(result.hits, (20,))
        self.assertEqual(result.amplitude, 1.0)
        self.assertEqual(result.binomial_deviance, 0.0)
        self.assertIsNone(result.confidence_intervals)

    def test_bound_unitary_subcircuits_are_accepted_in_both_inputs(self):
        theta = asin(sqrt(0.2))
        preparation_step = QuantumCircuit(1, global_phase=0.4)
        preparation_step.ry(2 * theta, 0)
        preparation_step.barrier()
        prepare = QuantumCircuit(1)
        prepare.append(preparation_step.to_instruction(), [0])

        grover_step = QuantumCircuit(1)
        grover_step.ry(4 * theta, 0)
        inner = QuantumCircuit(1)
        inner.append(grover_step.to_instruction(), [0])
        amplify = QuantumCircuit(1)
        amplify.append(inner.to_instruction(), [0])

        result = amplitude_estimation(prepare, amplify, objective_qubit=0, shots=4096, seed=3)
        self.assertAlmostEqual(result.amplitude, 0.2, delta=0.01)
        self.assertEqual(len(prepare.data), 1)
        self.assertEqual(len(amplify.data), 1)

    def test_reset_inside_subcircuit_is_rejected_before_sampling(self):
        step = QuantumCircuit(1)
        step.reset(0)
        composite = QuantumCircuit(1)
        composite.append(step.to_instruction(), [0])
        with patch("quafu_algorithms.algorithms.amplitude_estimation.run_counts") as run:
            with self.assertRaisesRegex(ValueError, "state_preparation"):
                amplitude_estimation(composite, objective_qubit=0)
            with self.assertRaisesRegex(ValueError, "grover_operator"):
                amplitude_estimation(QuantumCircuit(1), composite, objective_qubit=0)
        run.assert_not_called()

    def test_fractional_confidence_matches_float_with_returned_counts(self):
        record = {"job_id": "offline-confidence"}
        with patch("quafu_algorithms.algorithms.amplitude_estimation.run_counts",
                   return_value=(({"0": 30, "1": 10},), record)):
            outputs = [
                amplitude_estimation(QuantumCircuit(1), objective_qubit=0, backend="Baihua",
                                     confidence_level=level)
                for level in (0.95, Fraction(19, 20))
            ]
        self.assertEqual(outputs[0].confidence_intervals, outputs[1].confidence_intervals)
        self.assertIsInstance(outputs[1].confidence_level, float)
        self.assertEqual(outputs[1].shots, (40,))
        self.assertIs(outputs[1].record, record)

    def test_confidence_rounding_to_endpoint_rejected_before_submission(self):
        with patch("quafu_algorithms.algorithms.amplitude_estimation.run_counts") as run:
            for level in (Fraction(1, 10**400), 1 - Fraction(1, 10**40), 10**400):
                with self.subTest(level=level), self.assertRaisesRegex(ValueError, "confidence_level"):
                    amplitude_estimation(QuantumCircuit(1), objective_qubit=0, backend="Baihua",
                                         confidence_level=level)
        run.assert_not_called()

    def test_fit_failure_preserves_cloud_receipt_and_original_cause(self):
        record = {"job_id": "offline-fit", "groups": [{"counts": {"0": 40}}]}
        counts = (record["groups"][0]["counts"],)
        failure = RuntimeError("optimizer stopped")
        with patch("quafu_algorithms.algorithms.amplitude_estimation.run_counts",
                   return_value=(counts, record)), \
                patch("quafu_algorithms.algorithms.amplitude_estimation._fit", side_effect=failure):
            with self.assertRaises(AlgorithmExecutionError) as caught:
                amplitude_estimation(QuantumCircuit(1), objective_qubit=0, backend="Baihua")
            self.assertEqual(caught.exception.job_id, record["job_id"])
            self.assertIs(caught.exception.record, record)
            self.assertIs(caught.exception.__cause__, failure)

        with patch("quafu_algorithms.algorithms.amplitude_estimation._fit", side_effect=failure):
            with self.assertRaisesRegex(RuntimeError, "optimizer stopped"):
                amplitude_estimation(QuantumCircuit(1), objective_qubit=0)

    def test_profile_confidence_can_include_the_parameter_boundary(self):
        prepare = QuantumCircuit(1)
        prepare.x(0)
        result = amplitude_estimation(
            prepare, objective_qubit=0, powers=(0,), shots=20, confidence_level=0.95,
        )
        ((lower, upper),) = result.confidence_intervals
        self.assertEqual(result.confidence_level, 0.95)
        self.assertAlmostEqual(lower, exp(-chi2.ppf(0.95, df=1) / 40))
        self.assertEqual(upper, 1.0)

    def test_profile_confidence_keeps_disconnected_aliases(self):
        prepare = QuantumCircuit(1)
        confidence = 0.9
        with patch(
            "quafu_algorithms.algorithms.amplitude_estimation.run_counts",
            return_value=(({"0": 40, "1": 60},), None),
        ):
            result = amplitude_estimation(
                prepare, prepare, objective_qubit=0, powers=(1,),
                grid_size=25, confidence_level=confidence,
            )
        self.assertEqual(len(result.confidence_intervals), 3)
        self.assertTrue(any(lo <= result.amplitude <= hi for lo, hi in result.confidence_intervals))
        self.assertTrue(all(
            first[1] < second[0]
            for first, second in zip(result.confidence_intervals, result.confidence_intervals[1:])
        ))

    def test_baihua_fit_uses_returned_shot_totals(self):
        prepare = QuantumCircuit(1)
        counts = ({"0": 36, "1": 14}, {"0": 9, "1": 31})
        record = {"job_id": "archived"}
        with patch(
            "quafu_algorithms.algorithms.amplitude_estimation.run_counts", return_value=(counts, record)
        ) as run:
            result = amplitude_estimation(prepare, prepare, objective_qubit=0, powers=(0, 1), backend="Baihua")
        self.assertEqual(result.hits, (14, 31))
        self.assertEqual(result.shots, (50, 40))
        self.assertEqual(result.record, record)
        self.assertEqual(run.call_args.kwargs["backend"], "Baihua")

    def test_invalid_observations_and_circuits(self):
        with self.assertRaises(ValueError):
            estimate_amplitude([0], [11], [10])
        with self.assertRaises(ValueError):
            estimate_amplitude([0, 1], [1], [10])
        with self.assertRaises(TypeError):
            estimate_amplitude([True], [1], [10])
        with self.assertRaises(ValueError):
            estimate_amplitude([0, 20], [1, 1], [10, 10], grid_size=100)
        with self.assertRaises(ValueError):
            amplitude_estimation(QuantumCircuit(1), objective_qubit=0, powers=(1,))
        with self.assertRaises(ValueError):
            amplitude_estimation(QuantumCircuit(1), objective_qubit=1, powers=(0,))
        with self.assertRaises(ValueError):
            amplitude_estimation(QuantumCircuit(1), objective_qubit=0, powers=(0,), confidence_level=1.0)

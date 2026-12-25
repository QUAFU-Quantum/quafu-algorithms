"""Check VQC fitting, held-out prediction and archived count handling offline."""

import json
import re
from contextlib import redirect_stdout
from dataclasses import asdict
from fractions import Fraction
from io import StringIO
from pathlib import Path
from random import Random
from runpy import run_path
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from qiskit.quantum_info import Statevector

from quafu_algorithms.algorithms.vqc import VQCModel, vqc


class VQCTests(TestCase):
    def test_exact_probability_does_not_follow_the_threshold(self):
        for features, expected in (((0.25, 0.75), 0.75), ((0.25, 0.25), 0.25),
                                   ((1 / 3, 0.0), 0.25), ((2 / 3, 0.0), 0.75)):
            for threshold, label in ((np.nextafter(expected, 0), 1), (expected, 1),
                                     (np.nextafter(expected, 1), 0)):
                with self.subTest(features=features, threshold=threshold):
                    model = VQCModel((0.0, 0.0), threshold=threshold)
                    prediction = vqc(features, mode="predict", model=model)
                    self.assertEqual((prediction.probability, prediction.label), (expected, label))

    def test_exact_parity_at_endpoints_and_with_large_rotations(self):
        for features, expected in (((1.0, 1.0), 0.0), ((1.0, 0.0), 1.0)):
            model = VQCModel((0.0, 0.0), threshold=expected)
            prediction = vqc(features, mode="predict", model=model)
            self.assertEqual((prediction.probability, prediction.label), (expected, 1))
        for features, angles in (((1e-10,), (0.0,)), ((0.2, 0.4, 0.7), (1e308, -1e308, 0.45))):
            prediction = vqc(features, mode="predict", model=VQCModel(angles))
            state = Statevector.from_instruction(prediction.circuit)
            expected = state.probabilities([len(features) - 1])[1]
            np.testing.assert_allclose(prediction.probability, expected, rtol=1e-13, atol=0)

    def test_fractional_learning_rate_is_a_real_scalar(self):
        rows = [((0.25, 0.75), 0), ((0.4, 0.2), 1)]
        self.assertEqual(vqc(rows, mode="train", rate=Fraction(1, 2), steps=1),
                         vqc(rows, mode="train", rate=0.5, steps=1))
        for invalid in (True, Fraction(1, 10**400), Fraction(10**400, 1)):
            with self.assertRaisesRegex(ValueError, "rate"):
                vqc(rows, mode="train", rate=invalid)

    def test_multiqubit_parity_tie_and_neighbors(self):
        model = VQCModel((0.0,) * 10)
        # A single unbiased bit makes the parity exactly unbiased.
        data = [0.5] + [0.88] * 9
        tie = vqc(data, mode="predict", model=model)
        self.assertEqual((tie.probability, tie.label), (0.5, 1))
        higher = VQCModel(model.theta, threshold=np.nextafter(0.5, 1.0))
        self.assertEqual(vqc(data, mode="predict", model=higher).label, 0)
        for x, expected in ((0.5 - 1e-15, 0), (0.5 + 1e-15, 1)):
            prediction = vqc([x] + [0.0] * 9, mode="predict", model=model)
            self.assertEqual(prediction.label, expected)

    def test_public_examples_keep_the_training_threshold_when_rounding(self):
        directory = Path(__file__).resolve().parents[1] / "examples" / "vqc"
        markdown = (directory / "page-handoff.md").read_text(encoding="utf-8")
        source = re.search(r"\x60{3}python\n(.*?)\n\x60{3}", markdown, re.S).group(1)

        def custom_training(data, **options):
            if options["mode"] == "train":
                options.update(initial=(-0.1561, 0.2541), steps=0, threshold=0.65)
            return vqc(data, **options)

        with patch("quafu_algorithms.vqc", side_effect=custom_training), redirect_stdout(StringIO()) as output:
            namespace = {}
            exec(compile(source, "page-handoff.md", "exec"), namespace)
            self.assertEqual(namespace["predicted"].label, 0)
            page_output = output.getvalue()
            self.assertIn("理想预测：类别 0，概率 0.629412", page_output)
            with patch("sys.argv", ["run_vqc.py"]), redirect_stdout(StringIO()) as script:
                run_path(str(directory / "run_vqc.py"), run_name="__main__")
            self.assertEqual(script.getvalue(), page_output)

    def test_archived_case_training_and_prediction(self):
        rng = Random(42)
        features = [(rng.random(), rng.random()) for _ in range(120)]
        rows = [(x, int((x[0] >= 0.58) != (x[1] >= 0.43))) for x in features]
        trained = vqc(rows[:72], mode="train")
        self.assertLess(trained.loss, trained.initial_loss)
        model = VQCModel(**json.loads(json.dumps(asdict(trained.model))))
        correct = sum(vqc(x, mode="predict", model=model).label == label for x, label in rows[72:])
        self.assertEqual(correct, 45)

        submission = VQCModel(tuple(round(angle, 3) for angle in model.theta), threshold=model.threshold)
        self.assertEqual(submission.theta, (-0.156, 0.254))
        prediction = vqc((0.80, 0.30), mode="predict", model=submission)
        self.assertAlmostEqual(prediction.probability, 0.629412163545941)
        self.assertEqual(prediction.label, 1)
        self.assertIsNone(prediction.shots_returned)

    def test_prediction_uses_actual_baihua_counts_and_final_readout(self):
        model = VQCModel((-0.156, 0.254))
        counts = {"0": 417, "1": 607}
        history = {"job_id": "offline-vqc-job"}
        with patch("quafu_algorithms.algorithms.vqc.run_counts", return_value=((counts,), history)) as run:
            prediction = vqc((0.80, 0.30), mode="predict", model=model, backend="Baihua", shots=2048)
        self.assertEqual(run.call_args.kwargs["backend"], "Baihua")
        self.assertEqual(run.call_args.kwargs["shots"], 2048)
        measurement = prediction.circuit.data[-1]
        self.assertEqual(prediction.circuit.find_bit(measurement.qubits[0]).index, 1)
        self.assertEqual(prediction.circuit.find_bit(measurement.clbits[0]).index, 0)
        self.assertEqual(prediction.record, history)
        self.assertEqual(prediction.shots_returned, 1024)
        self.assertAlmostEqual(prediction.probability, 607 / 1024)
        self.assertEqual(prediction.label, 1)

    def test_one_feature_seeded_prediction_and_validation(self):
        model = vqc(zip([(0.0,), (1.0,)], np.array([False, True])), mode="train").model
        first = vqc((0.0,), mode="predict", model=model, shots=32, seed=7)
        second = vqc((0.0,), mode="predict", model=model, shots=32, seed=7)
        self.assertEqual(first.counts, second.counts)
        self.assertEqual(first.shots_returned, 32)
        self.assertEqual(first.label, 0)
        with self.assertRaises(ValueError):
            vqc((0.0, 0.5), mode="predict", model=model)
        with self.assertRaises(ValueError):
            vqc([((0.0,), 2)], mode="train")
        with self.assertRaises(ValueError):
            vqc([((0.0,), 0)], mode="train", backend="Baihua")

    def test_exact_prediction_includes_a_theoretical_tie(self):
        model = VQCModel((0.0, 0.0, 0.0))
        tie = vqc((0.2, 0.2, 0.5), mode="predict", model=model)
        self.assertEqual((tie.probability, tie.label), (0.5, 1))
        below = vqc((0.2, 0.2, 0.5 - 1e-10), mode="predict", model=model)
        self.assertLess(below.probability, 0.5)
        self.assertEqual(below.label, 0)

    def test_prediction_rejects_training_options_before_sampling(self):
        model = VQCModel((0.0,), threshold=0.75)
        with patch("quafu_algorithms.algorithms.vqc.run_counts") as sample:
            for options in ({"threshold": 0.8}, {"steps": 1}, {"rate": 0.1}, {"initial": (0.0,)}):
                with self.subTest(options=options), self.assertRaisesRegex(ValueError, "training-only"):
                    vqc((0.5,), mode="predict", model=model, backend="Baihua", **options)
            sample.assert_not_called()
        self.assertEqual(vqc((0.5,), mode="predict", model=model).label, 0)

"""Check VQC fitting, held-out prediction and archived count handling offline."""

import json
from dataclasses import asdict
from random import Random
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from quafu_algorithms.algorithms.vqc import VQCModel, vqc


class VQCTests(TestCase):
    def test_archived_case_training_and_prediction(self):
        rng = Random(42)
        features = [(rng.random(), rng.random()) for _ in range(120)]
        rows = [(x, int((x[0] >= 0.58) != (x[1] >= 0.43))) for x in features]
        trained = vqc(rows[:72], mode="train")
        self.assertLess(trained.loss, trained.initial_loss)
        model = VQCModel(**json.loads(json.dumps(asdict(trained.model))))
        correct = sum(vqc(x, mode="predict", model=model).label == label for x, label in rows[72:])
        self.assertEqual(correct, 45)

        submission = VQCModel(tuple(round(angle, 3) for angle in model.theta))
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

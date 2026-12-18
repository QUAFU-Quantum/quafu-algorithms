"""Check histogram replay, Toeplitz extraction, and draw commitment offline."""

import unittest
from hashlib import sha256
from math import log2
from unittest.mock import patch

import numpy as np

from quafu_algorithms.algorithms.qrng import commit_draw, fair_draw, qrng, toeplitz_extract


class QRNGTests(unittest.TestCase):
    def test_seed_reproduces_simulator_histogram(self):
        first = qrng(3, 128, seed=5)
        second = qrng(3, 128, seed=5)
        self.assertEqual(first, second)
        self.assertEqual(first.shots, 128)
        self.assertEqual(len(first.counts), 8)
        self.assertIsNone(first.record)

    def test_replay_tracks_actual_shots_and_rightmost_c0(self):
        result = qrng(3, backend="replay", counts={"001": 3, "100": 1, "000": 0})
        self.assertEqual(result.shots, 4)
        self.assertEqual(result.ones, (0.75, 0.0, 0.25))
        self.assertAlmostEqual(result.histogram_min_entropy, -log2(0.75))
        self.assertEqual(result.backend, "replay")

    def test_baihua_keeps_actual_counts_and_job_record(self):
        record = {"job_id": "archived"}
        with patch(
            "quafu_algorithms.algorithms.qrng.run_counts", return_value=(({"01": 12, "11": 3},), record)
        ) as run:
            result = qrng(2, 16, backend="Baihua")
        self.assertEqual(result.shots, 15)
        self.assertEqual(result.ones, (1, 0.2))
        self.assertEqual(result.record, record)
        self.assertEqual(run.call_args.kwargs["shots"], 16)

    def test_invalid_replay_is_rejected(self):
        for counts in ({"01": 2}, {"002": 2}, {"000": -1}, {"000": 0}, {"000": True}):
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                qrng(3, backend="replay", counts=counts)
        with self.assertRaises(ValueError):
            qrng(3, backend="replay", counts={"000": 1}, seed=4)
        with self.assertRaises(ValueError):
            qrng(21)


class ToeplitzTests(unittest.TestCase):
    def test_known_matrix_and_seed_padding(self):
        self.assertEqual(toeplitz_extract("1011", 3, "110101"), "110")
        self.assertEqual(toeplitz_extract([1, 0, 1, 1], 3, "11010100"), "110")
        self.assertEqual(toeplitz_extract(np.array([0, 1], dtype=np.uint8), 1, [0, 1]), "0")

    def test_invalid_bits_and_short_seed_are_rejected(self):
        for values in ("012", {0, 1}, {0: 1}, b"01", [0, 0.5], []):
            with self.subTest(values=values), self.assertRaises(ValueError):
                toeplitz_extract(values, 2, "0100")
        with self.assertRaisesRegex(ValueError, "at least 6 bits"):
            toeplitz_extract("1011", 3, "11010")
        with self.assertRaises(ValueError):
            toeplitz_extract("1011", 0, "110101")

    def test_synthetic_histogram_reproduces_the_256_bit_reference(self):
        # Use 1,024 synthetic eight-bit shots with unequal outcome counts.
        counts = {f"{value:08b}": 3 + 2 * (value % 2) for value in range(256)}
        raw = "".join(bits * count for bits, count in sorted(counts.items()))
        seed = "".join(f"{byte:08b}" for byte in np.random.default_rng(20260929).bytes(1056))
        extracted = toeplitz_extract(raw, 256, seed)
        self.assertEqual(len(raw), 8192)
        self.assertEqual(extracted.count("1"), 118)
        self.assertEqual(
            sha256(extracted.encode("ascii")).hexdigest(),
            "6818caf30c96d1e5fa19349fdc29a5e6df3dd5a2f913412597eef28cda296362",
        )


class FairDrawTests(unittest.TestCase):
    def setUp(self):
        self.candidates = ["A", "B", "C", "D", "E"]
        self.counts = {"01": 5, "10": 3}
        self.seed = bytes(range(32))
        self.published = commit_draw(self.candidates, 2, self.counts, draw_id="review-2026")

    def test_fair_draw_replays_and_does_not_reuse_candidates(self):
        options = {"draw_id": "review-2026", "commitment": self.published, "public_seed": self.seed}
        replayed = fair_draw(self.candidates, 2, {"10": 3, "00": 0, "01": 5}, **options)
        self.assertEqual(replayed, fair_draw(self.candidates, 2, self.counts, **options))
        self.assertEqual(len(set(replayed.selected)), 2)
        self.assertEqual(replayed.commitment, self.published)

    def test_commitment_rejects_changed_histogram_roster_draw_size_and_reference(self):
        options = {"draw_id": "review-2026", "commitment": self.published, "public_seed": self.seed}
        for candidates, k, counts in (
            (self.candidates, 2, {"01": 4, "10": 3}),
            (list(reversed(self.candidates)), 2, self.counts),
            (self.candidates, 3, self.counts),
        ):
            with self.subTest(candidates=candidates, k=k, counts=counts), self.assertRaises(ValueError):
                fair_draw(candidates, k, counts, **options)
        with self.assertRaises(ValueError):
            fair_draw(self.candidates, 2, self.counts, **{**options, "draw_id": "different"})
        with self.assertRaises(ValueError):
            fair_draw(self.candidates, 2, self.counts, **{**options, "public_seed": b"short"})
        with self.assertRaises(ValueError):
            commit_draw(["A", "A"], 1, self.counts, draw_id="review-2026")

    def test_sampling_rejects_a_value_outside_the_uniform_range(self):
        candidates = ["A", "B", "C"]
        commitment = commit_draw(candidates, 1, self.counts, draw_id="review-2026")

        class FixedDigest:
            def __init__(self, value):
                self.value = value

            def digest(self):
                return self.value.to_bytes(32, "big")

        with patch("quafu_algorithms.algorithms.qrng.commit_draw", return_value=commitment), patch(
            "quafu_algorithms.algorithms.qrng.sha256",
            side_effect=[sha256(), FixedDigest((1 << 256) - 1), FixedDigest(2)],
        ) as digest:
            result = fair_draw(
                candidates, 1, self.counts,
                draw_id="review-2026", commitment=commitment, public_seed=self.seed,
            )
        self.assertEqual(digest.call_count, 3)
        self.assertEqual(result.selected, ("C",))

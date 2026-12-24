"""The tests use small, reordered stand-ins for the external DES24 chain."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from refit.sampling import sample


CHAIN = """#weight cosmological_parameters--wa cosmological_parameters--h0 cosmological_parameters--w cosmological_parameters--omega_m post
#sampler=polychord
0 -2.0 0.65 -0.70 0.31 900
1 -1.0 0.67 -0.80 0.32 -12
3 -0.5 0.69 -0.90 0.33 -87
#nsample=3
"""


class SamplingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "chain.txt"
        self.path.write_text(CHAIN, encoding="utf-8")

    def test_column_names_units_multiplicity_and_random_order(self):
        result = sample(self.path, 10, seed=15)
        a, b = [-0.8, -1.0, 0.32, 67.0], [-0.9, -0.5, 0.33, 69.0]
        np.testing.assert_allclose(result, [b, b, b, a, b, a, b, b, b, b])
        np.testing.assert_array_equal(result, sample(self.path, 10, seed=15))

    def test_draw_density_uses_linear_weights_once(self):
        result = sample(self.path)
        self.assertEqual(result.shape, (11000, 4))
        self.assertFalse(np.any(result[:, 0] == -0.7))
        self.assertAlmostEqual(np.mean(result[:, 0] == -0.9), 0.75, delta=0.02)

    def test_invalid_request(self):
        for kwargs in ({"n": 0}, {"n": 1.5}, {"seed": -1}, {"seed": None}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                sample(self.path, **kwargs)

    def test_no_positive_weight(self):
        zeroed = CHAIN.replace("1 -1.0", "0 -1.0").replace("3 -0.5", "0 -0.5")
        self.path.write_text(zeroed, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "positive total"):
            sample(self.path, 1)

    def test_malformed_chain(self):
        for source, replacement in (
            ("weight", "log_weight"), ("post", "weight"), ("post", ""),
            ("polychord", "emcee"), ("nsample=3", "nsample=4"),
            ("1 -1.0", "-1 -1.0"), ("1 -1.0", "nan -1.0"),
            ("3 -0.5", "inf -0.5"), ("-0.90", "nan"), ("0.69", "69"),
            ("0.31", "-0.1"),
        ):
            with self.subTest(replacement=replacement), self.assertRaises(ValueError):
                self.path.write_text(CHAIN.replace(source, replacement), encoding="utf-8")
                sample(self.path, 1)

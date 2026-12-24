import unittest

import numpy as np

from refit.run import fit_draws


class TestRun(unittest.TestCase):
    def test_probe_isolation_and_multiplicities(self):
        calls = []

        def sne(w0, wa, om, h0):
            calls.append(w0)
            if w0 == -1:
                raise ValueError("test failure")
            return om, .01

        def independent(w0, wa, om, h0):
            return om, .02, h0, .5

        a = [-.7, -.8, .32, 68]
        b = [-1, 0, .3, 70]
        draws = [a, b, a]
        data = fit_draws(draws, dict(sne=sne, bao=independent, cmb=independent))
        self.assertEqual(len(calls), 2)
        np.testing.assert_equal(data["draws"], draws)
        np.testing.assert_equal(data["sne"][0], data["sne"][2])
        self.assertTrue(np.isnan(data["sne"][1]).all())
        self.assertIn("test failure", data["sne_status"][1])
        for key in ("bao", "cmb"):
            self.assertTrue(np.isfinite(data[key]).all())
            np.testing.assert_equal(data[key][:, 0], [.32, .3, .32])

    def test_bad_width_is_flagged(self):
        result = fit_draws([[-1, 0, .3, 70]], {
            "sne": lambda *a: (.3, 0), "bao": lambda *a: (.3, .01, 70, np.nan),
            "cmb": lambda *a: (.3, .01, 70, 1)})
        for key in ("sne", "bao"):
            self.assertNotEqual(result[key + "_status"][0], "ok")
        self.assertEqual(result["cmb_status"][0], "ok")

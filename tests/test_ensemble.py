"""Check all three probes on the exact gap in the archived run."""
import base64
import hashlib
import pickletools
import struct
import unittest

import numpy as np

from refit import bao, cmb, sne
from refit.curves import build
from refit.run import DATA, fit_draws


class EnsembleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fitters = dict(sne=sne.make_fitter(DATA), bao=bao.fit, cmb=cmb.fit)

    def test_archived_strip(self):
        # Read only the 5-float input buffers in this specific file without
        # unpickling the archive or importing any of the old analysis code.
        path = DATA / "results_for_h_omm_with_snecov_correct_obh2_marginalH0.pkl"
        raw = path.read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),
                         "5babc4eb3a59a6a7da4a57f182cb8bf240646c73fff17ca1653d2d6c0a1ec2b8")
        p = np.array([struct.unpack("<5d", x)[:4] for op, x, _ in pickletools.genops(raw)
                      if op.name == "SHORT_BINBYTES" and len(x) == 40])
        self.assertEqual(p.shape, (11000, 4))
        w0, wa = p[:, :2].T
        region = (-.92 < w0) & (w0 < -.61) & (np.abs(wa + 5.63*(1+w0) - .26) < .025)
        self.assertEqual(region.sum(), 318)
        fits = fit_draws(p[region], self.fitters)
        for key in self.fitters:
            np.testing.assert_equal(fits[key + "_status"], np.full(318, "ok"))
        self.assertEqual(len(build(fits)["points"]), 318)

    def test_display_and_injection(self):
        draws = np.tile([-1, 0, .316, 67.24], (3, 1))
        data = fit_draws(draws, self.fitters)
        result = build(data)
        self.assertEqual(result["counts"], [1, 2, 3])
        for mode, (n, expected) in enumerate(((3, .316), (2, 67.24))):
            peaks, payload = result["modes"][mode][-1]
            np.testing.assert_allclose(peaks, [expected]*n, rtol=0, atol=1e-6)
            self.assertEqual(len(base64.b64decode(payload)), n*241*2)
        data["sne"][0, 1] = np.nan
        with self.assertRaises(ValueError):
            build(data)

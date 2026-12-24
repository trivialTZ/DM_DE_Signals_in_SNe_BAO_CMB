"""Check the SNe fitter against the full, uncompressed survey likelihood."""

import unittest
from pathlib import Path

import numpy as np
from scipy.integrate import quad_vec
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize_scalar

from refit.sne import make_fitter


DATA = Path(__file__).resolve().parents[1] / "data"


class SNeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fit = staticmethod(make_fitter(DATA))

    def test_lcdm_closure(self):
        for om in (.02, .25, .315, .7):
            with self.subTest(om=om):
                best, sigma = self.fit(-1., 0., om, 68.)
                self.assertAlmostEqual(best, om, delta=2e-8)
                self.assertTrue(np.isfinite(sigma) and sigma > 0)

    def test_intercept_absorbs_h0(self):
        self.assertEqual(self.fit(-.727, -1.05, .316, 67.24),
                         self.fit(-.727, -1.05, .316, 74.))

    def test_full_covariance_reference(self):
        # Independently integrate at all 1,829 redshifts and solve for the
        # intercept with the original matrix. No Chebyshev projection.
        z, err = np.loadtxt(DATA / "DES-SN5YR_HD.csv", delimiter=",",
                            skiprows=1, usecols=(4, 6), unpack=True)
        cov = np.loadtxt(DATA / "STAT+SYS.txt.gz", skiprows=1).reshape(len(z), len(z))
        cov += np.diag(err**2)
        factor = cho_factor(cov)
        one = cho_solve(factor, np.ones(len(z)))

        def mu(m, w=-1., wa=0.):
            def integrand(t):
                a = 1 / (1+t*z)
                de = a**(-3*(1+w+wa)) * np.exp(-3*wa*(1-a))
                return z / np.sqrt(m/a**3 + (1-m)*de)

            integral, _ = quad_vec(integrand, 0., 1., epsrel=1e-12)
            return 5*np.log10((1+z) * integral)

        for w0, wa in ((-.727, -1.05), (-.8, -.866), (-1.3, .35)):
            with self.subTest(w0=w0, wa=wa):
                mock = mu(.316, w0, wa)

                def chi2(m):
                    delta = mock - mu(m)
                    residual = delta - (one @ delta) / one.sum()
                    return residual @ cho_solve(factor, residual)

                ref = minimize_scalar(chi2, bracket=(.075, .3, .7), method="brent")
                self.assertTrue(ref.success)
                step = 1e-4
                second = (chi2(ref.x-step) - 2*ref.fun + chi2(ref.x+step)) / step**2
                best, sigma = self.fit(w0, wa, .316, 68.)
                self.assertAlmostEqual(best, ref.x, delta=2e-7)
                self.assertAlmostEqual(sigma, np.sqrt(2/second), delta=1e-7)

    def test_bad_mock(self):
        for args in ((np.nan, 0, .3, 68.), (-1., np.inf, .3, 68.),
                     (-1., 0., 0., 68.), (-1., 0., .3, 0.)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.fit(*args)

    def test_boundary_has_no_two_sided_error(self):
        with self.assertRaisesRegex(RuntimeError, "edge"):
            self.fit(-1., 0., .0005, 68.)

"""Cross-check the BAO profile fit with direct integration and a 2-D search."""

import math
import unittest

import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize

from refit import bao


# Error propagation at the original notebook's (0.3, 70) fiducial cosmology.
SIGMA = np.array([
    0.15, 0.1487076655493149, 0.1969958528973559, 0.1694232428009126,
    0.3657621799182599, 0.67, 0.4503917118734821,
    0.02361165326329859, 0.03654867362120248, 0.03482655483200770,
    0.09344397510863693, 0.1714783118311875,
])


def reference(w0, wa, om, h0):
    """Compute both observables by integrating in scale factor."""
    def dh(a):
        density = a**(-3 * (1 + w0 + wa)) * math.exp(3 * wa * (a - 1))
        return 299792.458 / h0 / math.sqrt(om / a**3 + (1 - om) * density)

    rd = (147.05 * (0.1432 / (om * (h0 / 100)**2))**0.23
          * (3.04 / 3.046)**0.1 * (0.02236 / 0.02218)**0.13)
    dv, fap = [], []
    for i, z in enumerate([0.295, 0.51, 0.706, 0.93, 1.317, 1.491, 2.33]):
        a = 1 / (1 + z)
        dm = quad(lambda u: dh(u) / u**2, a, 1, epsrel=1e-12)[0]
        dv.append((z * dm * dm * dh(a))**(1 / 3) / rd)
        if i not in (0, 5):
            fap.append(dm / dh(a))
    return np.array(dv + fap)


class BaoTests(unittest.TestCase):
    def test_notebook_errors(self):
        np.testing.assert_allclose(np.r_[bao._SV, bao._SF], SIGMA, rtol=1e-12)

    def test_lcdm_recovers_input(self):
        for m, h in [(0.31, 68), (0.24, 74), (0.41, 63)]:
            best_m, sm, best_h, sh = bao.fit(-1, 0, m, h)
            np.testing.assert_allclose([best_m, best_h], [m, h], rtol=1e-11)
            self.assertTrue(sm > 0 and sh > 0)

    def test_independent_fit_and_curvature(self):
        # The second example is particularly sensitive to substituting wa for w0.
        for params in [(-0.727, -1.05, 0.316, 67.24), (-0.95612, -0.11437, 0.31067, 67.55788)]:
            with self.subTest(params=params):
                mock = reference(*params)

                def nll(theta):
                    residual = (reference(-1, 0, *theta) - mock) / SIGMA
                    return 0.5 * (residual @ residual)

                opt = minimize(nll, params[2:], method="Nelder-Mead",
                               options={"xatol": 1e-9, "fatol": 1e-12})
                self.assertTrue(opt.success, opt.message)
                m, sm, h, sh = bao.fit(*params)
                np.testing.assert_allclose([m, h], opt.x, rtol=1e-7)

                # Independent central differences in physical coordinates,
                # including off-diagonal curvature and nonzero residuals.
                x = opt.x
                dm, dh = np.diag([3e-5, 0.002])
                mm = (nll(x + dm) - 2*nll(x) + nll(x - dm)) / dm[0]**2
                hh = (nll(x + dh) - 2*nll(x) + nll(x - dh)) / dh[1]**2
                mh = (nll(x + dm + dh) - nll(x + dm - dh) - nll(x - dm + dh)
                      + nll(x - dm - dh)) / (4 * dm[0] * dh[1])
                covariance = np.linalg.inv([[mm, mh], [mh, hh]])
                np.testing.assert_allclose([sm, sh], np.sqrt(covariance.diagonal()), rtol=1e-6)

    def test_failed_fits_are_explicit(self):
        for params in [(np.nan, 0, 0.31, 68), (-1, 0, 0, 70), (-1, 0, 0.3, 120)]:
            with self.subTest(params=params), self.assertRaises(ValueError):
                bao.fit(*params)


if __name__ == "__main__":
    unittest.main()

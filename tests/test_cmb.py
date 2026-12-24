"""Regression tests for the compressed CMB fit. No Astropy dependency."""

import unittest

import numpy as np

from refit.cmb import _shifts, fit


class CMBTests(unittest.TestCase):
    def test_mock_against_original_astropy_quadrature(self):
        # cmb_v1.la_rzs_from_cosmoparams with Astropy 7.2.2, reordered to (R, l_A).
        for args, reference in (
            ((0.316, 67.24, -0.727, -1.05), (1.7465180335651798, 301.7786498129467)),
            ((0.300, 70.0, -1.0, 0.0), (1.7388150663584696, 298.36276853426006)),
            ((0.280, 65.0, -0.89, 0.45), (1.6685693025142014, 302.50771276722725)),
        ):
            with self.subTest(args=args):
                np.testing.assert_allclose(_shifts(*args), reference, rtol=1e-10)

    def test_lcdm_injections(self):
        for om, h0 in ((0.3, 70.0), (0.25, 51.0), (0.35, 99.0)):
            with self.subTest(om=om, h0=h0):
                m, dm, h, dh = fit(-1, 0, om, h0)
                np.testing.assert_allclose([m, h], [om, h0], rtol=1e-10)
                self.assertTrue(dm > 0 and dh > 0)

    def test_archived_best_fits(self):
        # Rows 2 and 3838 (zero-based) of the Figure 3 marginalH0 archive.
        # Allow the stopping tolerance of the original Nelder-Mead search.
        for params, m_ref, h_ref in (
            ((-0.794072900941973, -0.52704802898133, 0.334547742421879, 64.5216572903399),
             0.31631052434857043, 66.35564965593687),
            ((-0.956122487659982, -0.114371108282253, 0.310665501398606, 67.55787503049861),
             0.3071277602874992, 67.94583013805303),
        ):
            with self.subTest(params=params):
                m, _, h, _ = fit(*params)
                self.assertAlmostEqual(m, m_ref, delta=3e-6)
                self.assertAlmostEqual(h, h_ref, delta=2e-4)

    def test_shift_match_and_linearized_errors(self):
        m, dm, h, dh = fit(-0.727, -1.05, 0.316, 67.24)
        np.testing.assert_allclose(_shifts(m, h), _shifts(0.316, 67.24, -0.727, -1.05),
                                   rtol=1e-10)
        # Check derivatives and observable order using real central differences.
        jac = np.column_stack((
            (_shifts(m + 1e-5, h) - _shifts(m - 1e-5, h)) / 2e-5,
            (_shifts(m, h + 1e-3) - _shifts(m, h - 1e-3)) / 2e-3,
        ))
        cov = np.array([[0.000043, 0.000328], [0.000328, 0.011046]])
        fisher = jac.T @ np.linalg.solve(cov, jac)
        np.testing.assert_allclose([dm, dh], np.sqrt(np.diag(np.linalg.inv(fisher))),
                                   rtol=1e-7)

    def test_reject_invalid_or_infeasible_mocks(self):
        for params in ((np.nan, 0, .3, 70), (-1, 0, .01, 70), (-1, 0, .3, 45),
                       (0, -.02, .35, 67)):
            with self.subTest(params=params), self.assertRaises(ValueError):
                fit(*params)

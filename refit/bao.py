"""Flat ΛCDM fits to the noiseless Figure 3 BAO mocks.

The original diagonal likelihood has seven D_V/r_d and five F_AP measurements.
Both come from one flat CPL expansion history with radiation neglected. The
drag scale uses the paper's DESI Y1 approximation with fixed Ω_b h² = 0.02218.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq


_Z = np.array([0.295, 0.510, 0.706, 0.930, 1.317, 1.491, 2.330])
_AP = [1, 2, 3, 4, 6]
_C = 299792.458  # km/s
_H_REF = 70.0  # km/s/Mpc

# The first column evaluates 1/E(z) at each redshift. The remaining columns
# integrate it from 0 to z by Gauss-Legendre quadrature, giving H0 D_M / c.
_nodes, _weights = np.polynomial.legendre.leggauss(64)
_X = 1 + _Z[:, None] * np.r_[1.0, (_nodes + 1) / 2]
_Q = _Z[:, None] * (_weights / 2)
_X3 = _X**3


def _distances(inv_e):
    return (_Q * inv_e[:, 1:]).sum(axis=1), inv_e[:, 0]


def _drag(om, h0):
    return (147.05 * (om * (h0 / 100)**2 / 0.1432)**-0.23
            * (3.046 / 3.04)**-0.1 * (0.02218 / 0.02236)**-0.13)


def _errors():
    """Reproduce dommbacktowowa.ipynb's first cell, including its fiducial r_d."""
    dm, dh = _distances((1 + 0.3 * (_X3 - 1))**-0.5)
    dm *= _C / (_H_REF * 147.18)
    dh = dh * (_C / (_H_REF * 147.18))
    frac_m = np.array([0, 0.25, 0.32, 0.28, 0.69, 0, 0.94]) / dm
    frac_h = np.array([0, 0.61, 0.60, 0.35, 0.42, 0, 0.17]) / dh
    rho = np.array([0, -0.445, -0.420, -0.389, -0.444, 0, -0.447])
    cov = rho * frac_m * frac_h
    dv = np.cbrt(_Z * dm**2 * dh)
    sv = dv / 3 * np.sqrt(4 * frac_m**2 + frac_h**2 + 4 * cov)
    sv[[0, 5]] = [0.15, 0.67]  # isotropic measurements only
    sf = dm / dh * np.sqrt(frac_m**2 + frac_h**2 - 2 * cov)
    return sv, sf[_AP]


_SV, _SF = _errors()


def _observables(inv_e, om, h0):
    dm, dh = _distances(inv_e)
    dv = np.cbrt(_Z * dm**2 * dh) * (_C / (h0 * _drag(om, h0)))
    return dv / _SV, (dm / dh)[_AP] / _SF


def fit(w0: float, wa: float, om: float, h0: float) -> tuple[float, float, float, float]:
    """Return Ω_m, σ(Ω_m), H0, σ(H0) for an interior ΛCDM optimum.

    H0 and its uncertainty are in km/s/Mpc. Errors come from the inverse
    Hessian of χ²/2, including residual-dependent terms for non-ΛCDM mocks.
    A fit outside the likelihood bounds has no two-sided local error here.
    """
    if not np.isfinite([w0, wa, om, h0]).all() or not (0 < om <= 1 and h0 > 0):
        raise ValueError("Expected finite CPL parameters, 0 < Ω_m ≤ 1 and positive H0")

    with np.errstate(over="raise", invalid="raise", divide="raise"):
        de = np.exp(3 * ((1 + w0 + wa) * np.log(_X) - wa * (1 - 1 / _X)))
        mock_v, mock_f = _observables((om * _X3 + (1 - om) * de)**-0.5, om, h0)

    def profile(m, curvature=False):
        # In ΛCDM the entire H0 dependence is a scale s=(H0/H_ref)^(-0.54)
        # on D_V/r_d. For fixed m, least squares gives s in closed form.
        inv_e = (1 + m * (_X3 - 1))**-0.5
        v, f = _observables(inv_e, m, _H_REF)
        s = (v @ mock_v) / (v @ v)
        rv, rf = s * v - mock_v, f - mock_f

        # Differentiate the integrated distances with respect to Ω_m.
        g = -0.5 * (_X3 - 1) * inv_e**2
        dm, dh = _distances(inv_e)
        dm1, dh1 = _distances(g * inv_e)
        lm, lh = dm1 / dm, dh1 / dh
        lv = (2 * lm + lh) / 3 + 0.23 / m
        lf = (lm - lh)[_AP]
        v1, f1 = v * lv, f * lf
        if not curvature:
            return s * (rv @ v1) + rf @ f1

        dm2, dh2 = _distances(3 * g**2 * inv_e)
        lm2, lh2 = dm2 / dm - lm**2, dh2 / dh - lh**2
        v2 = v * (lv**2 + (2 * lm2 + lh2) / 3 - 0.23 / m**2)
        f2 = f * (lf**2 + (lm2 - lh2)[_AP])
        # Full two-dimensional Hessian in (m, s) at the stationary point.
        mm = s**2 * (v1 @ v1) + s * (rv @ v2) + f1 @ f1 + rf @ f2
        ms = s * (v1 @ v) + rv @ v1
        return s, np.array([[mm, ms], [ms, v @ v]])

    lo, hi = 0.001, 3.0
    if not profile(lo) < 0 < profile(hi):
        raise ValueError("BAO fit has no bracketed interior Ω_m minimum")
    best_m = brentq(profile, lo, hi, xtol=1e-13)
    scale, hessian = profile(best_m, curvature=True)
    best_h = _H_REF * scale**(-1 / 0.54)
    if not 50 < best_h < 100:
        raise ValueError("BAO optimum outside the open H0 range (50, 100)")
    if not np.isfinite(hessian).all() or np.linalg.eigvalsh(hessian)[0] <= 0:
        raise ValueError("BAO Hessian is non-finite or not positive definite")
    sig_m, sig_s = np.sqrt(np.diag(np.linalg.inv(hessian)))
    sig_h = best_h * sig_s / (0.54 * scale)
    return best_m, float(sig_m), float(best_h), float(sig_h)

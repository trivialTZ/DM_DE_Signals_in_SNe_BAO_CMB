"""Fit the two compressed CMB observables used for the Figure 3 simulation.

The mock and the flat ΛCDM fit both follow cmb_v1.py. The covariance order
is (R, l_A), as in log_likelihood_cmb, the reverse of cmb_v1's output.
All distances below are in units of c/H0, which cancel from R and l_A.
"""

import numpy as np
from scipy.optimize import least_squares

# Fixed physical baryon density and sound-speed factor from cmb_v1.py.
_WB = 0.02218
_BARYON_LOADING = 3 * _WB / (4 * 2.469e-5)
_G1 = 0.0783 * _WB**-0.238 / (1 + 39.5 * _WB**0.763)
_G2 = 0.560 / (1 + 21.1 * _WB**1.81)
_Z_FACTOR = 1048 * (1 + 0.00124 * _WB**-0.738)

# The expansion rate in cmb_v1.py uses Astropy's photon density at 2.7255 K,
# slightly different from the rounded number used for baryon loading.
_WG = 2.47297532871409e-5
_COV = np.array([[0.000043, 0.000328], [0.000328, 0.011046]])
_WHITEN = np.linalg.inv(np.linalg.cholesky(_COV))
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(64)
_T = (_NODES + 1) / 2
_WEIGHTS /= 2


def _radiation(a):
    """Physical photon plus neutrino density times a^4, in units of ρcrit/h²."""
    # Astropy's Komatsu et al. (2011) fit, two massless species and one
    # with m_nu/(k_B T_nu,0) = 357.91212 (0.06 eV). Neff = 3.046.
    massive = (1 + (0.3173 * 357.9121209673803 * a)**1.83)**0.54644808743
    return _WG * (1 + 0.22710731766 * (3.046 / 3) * (2 + massive))


_RAD_TODAY = _radiation(1.0)


def _shifts(om, h0, w0=-1.0, wa=0.0):
    """Return (R, l_A). Complex arguments are used for the local derivatives."""
    h2 = (h0 / 100)**2
    z_star = _Z_FACTOR * (1 + _G1 * (om * h2)**_G2)
    a_star = 1 / (1 + z_star)
    ode = 1 - om - _RAD_TODAY / h2

    def integrand(a):
        # 1 / (a² E(a)) in flat CPL. Keeping a^4 in the denominator
        # regularizes the radiation-dominated limit at small a.
        de = a**4 if (w0 == -1 and wa == 0) else (
            a**(1 - 3 * (w0 + wa)) * np.exp(3 * wa * (a - 1))
        )
        return 1 / np.sqrt(om * a + _radiation(a) / h2 + ode * de)

    # Integrate from a_star to 1 in log(a), and from 0 to a_star in a.
    span = np.log1p(z_star)
    a = np.exp(-span * _T)
    distance = span * (_WEIGHTS @ (a * integrand(a)))
    a = a_star * _T
    sound = a_star * (_WEIGHTS @ (integrand(a) / np.sqrt(3 * (1 + _BARYON_LOADING * a))))
    return np.array([np.sqrt(om) * distance, np.pi * distance / sound])


def fit(w0, wa, om, h0):
    """Return (Ωm, σΩm, H0, σH0) inferred from the mock (R, l_A).

    Both compressed observables must be matched. The covariance follows
    from the inverse whitened Jacobian at the zero-residual solution.
    H0 and its uncertainty are in km/s/Mpc.
    """
    if not np.isfinite([w0, wa, om, h0]).all() or not (0 < om < 1 and h0 > 0):
        raise ValueError("CMB mock requires finite inputs, 0 < Ωm < 1 and H0 > 0")
    if om * (h0 / 100)**2 < _WB:
        raise ValueError("CMB mock has less matter than the assumed baryon density")
    target = _shifts(om, h0, w0, wa)
    if not np.isfinite(target).all():
        raise ValueError("Nonfinite CMB mock shift parameters")

    def residual(theta):
        return _WHITEN @ (_shifts(*theta) - target)

    # Optimize within the CMB likelihood bounds. Complex-step derivatives
    # avoid subtracting nearly identical model evaluations near the minimum.
    bounds = ([0.03, 50.0], [1.0, 100.0])
    start = np.clip([om, h0], *bounds)
    result = least_squares(residual, start, jac="cs", bounds=bounds, x_scale="jac",
                           ftol=1e-12, xtol=1e-12, gtol=1e-12)
    m, h = result.x
    if not result.success or np.linalg.norm(result.fun) > 1e-6 or np.any(result.active_mask):
        raise ValueError(f"CMB shifts cannot be matched inside the fit bounds "
                         f"(Ωm={m:.7g}, H0={h:.7g}, χ²={2*result.cost:.6g})")
    inverse = np.linalg.inv(result.jac)
    sigma_m, sigma_h = np.linalg.norm(inverse, axis=1)
    if not np.isfinite([sigma_m, sigma_h]).all() or min(sigma_m, sigma_h) <= 0:
        raise ValueError("Invalid CMB covariance")
    return float(m), float(sigma_m), float(h), float(sigma_h)

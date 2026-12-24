"""Fit flat LCDM to a noiseless DES-SN5YR CPL mock.

Absolute magnitude and H0 enter through one additive intercept. Profiling it
out is equivalent to marginalizing with a flat intercept prior here, since
the covariance is fixed. Only the distance shape constrains Omega_m.
"""

import gzip
from pathlib import Path

import numpy as np
from numpy.polynomial.chebyshev import chebpts1, chebvander
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import minimize_scalar


_BOUNDS = (0.001, 3.0)  # Figure 3 likelihood domain
_LOG_MAG = 5.0 / np.log(10.0)


def _survey(data_dir):
    """Rebuild the covariance using the two files shipped with the repository."""
    data_dir = Path(data_dir)
    table = np.genfromtxt(data_dir / "DES-SN5YR_HD.csv", delimiter=",", names=True,
                          usecols=("zHEL", "MUERR_FINAL"))
    z, err = table["zHEL"], table["MUERR_FINAL"]
    if z.size < 2 or not np.all(np.isfinite(z) & np.isfinite(err) & (z > 0) & (err > 0)):
        raise ValueError("Expected finite, positive DES-SN5YR zHEL and MUERR_FINAL")
    with gzip.open(data_dir / "STAT+SYS.txt.gz", "rt") as stream:
        if int(stream.readline()) != z.size:
            raise ValueError("DES-SN5YR covariance size does not match the Hubble diagram")
        cov = np.loadtxt(stream).reshape(z.size, z.size)
    # The supplied matrix omits the per-object statistical variance.
    cov[np.diag_indices_from(cov)] += err**2
    if not np.allclose(cov, cov.T, rtol=1e-10, atol=1e-13):
        raise ValueError("Asymmetric DES-SN5YR covariance")
    return z, cholesky(cov, lower=True)


def make_fitter(data_dir):
    """Return fit(w0, wa, om, h0) -> (Omega_m_LCDM, sigma_Omega_m).

    Build once per survey. Inputs describe a flat CPL mock without radiation,
    with h0 in km/s/Mpc. The value of h0 cancels from the profile. A boundary
    optimum has no two-sided curvature error in the likelihood domain and
    raises RuntimeError.
    """
    z, lower = _survey(data_dir)
    # Interpolate smooth 5 log10[D_M H0 / (c z)] at every survey redshift.
    # Compress the full precision matrix once. No supernovae are binned.
    n = 48
    nodes = chebpts1(n)
    basis = chebvander(2*z/z.max()-1, n-1)
    interp = np.linalg.solve(chebvander(nodes, n-1).T, basis.T).T
    whitened = solve_triangular(lower, interp, lower=True)
    weight = whitened.T @ whitened
    intercept = weight.sum(axis=0) / weight.sum()

    # Gauss-Legendre integration of 1/E(z), divided by the integration length.
    x, quadrature = np.polynomial.legendre.leggauss(n)
    u = z.max() * (nodes[:, None]+1) * (x+1) / 4
    quadrature *= 0.5
    matter = (1+u)**3
    q = matter-1
    log_a_inv, one_minus_a = np.log1p(u), u/(1+u)

    def centered(v):
        return v - intercept @ v

    def fit(w0, wa, om, h0):
        w0, wa, om, h0 = map(float, (w0, wa, om, h0))
        if not np.all(np.isfinite([w0, wa, om, h0])) or not (0 < om <= 1 and h0 > 0):
            raise ValueError("SNe mock requires finite inputs, 0 < om <= 1 and positive h0")
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                g = 3*(1+w0+wa)*log_a_inv - 3*wa*one_minus_a
                inv_e = (om*matter + (1-om)*np.exp(g))**(-0.5)
                mock = _LOG_MAG * np.log(inv_e @ quadrature)
        except FloatingPointError as exc:
            raise ValueError("Invalid expansion history for the SNe CPL mock") from exc
        if not np.isfinite(mock).all():
            raise ValueError("Nonfinite SNe mock distance")

        def half_chi2(m):
            distance = ((1+m*q)**(-0.5)) @ quadrature
            r = centered(mock - _LOG_MAG*np.log(distance))
            return 0.5 * (r @ weight @ r)

        result = minimize_scalar(half_chi2, bounds=_BOUNDS, method="bounded",
                                 options={"xatol": 1e-12})
        if not result.success or not np.isfinite([result.fun, result.x]).all():
            raise RuntimeError(f"SNe profile minimization failed: {result.message}")
        best = float(result.x)
        if min(best-_BOUNDS[0], _BOUNDS[1]-best) <= 1e-7:
            raise RuntimeError(f"SNe minimum at the edge of Omega_m range {_BOUNDS}")

        # Retain the residual term in the observed curvature because a CPL
        # mock need not fit the LCDM model exactly.
        f = (1+best*q)**(-0.5)
        distance = f @ quadrature
        first = (-0.5*q*f**3) @ quadrature
        second = (0.75*q**2*f**5) @ quadrature
        r = centered(mock - _LOG_MAG*np.log(distance))
        slope = centered(_LOG_MAG*first/distance)
        bend = centered(_LOG_MAG*(second/distance - (first/distance)**2))
        curvature = slope @ weight @ slope - bend @ weight @ r
        if not np.isfinite(curvature) or curvature <= 0:
            raise RuntimeError("SNe profile has nonpositive or nonfinite curvature")
        sigma = float(1 / np.sqrt(curvature))
        if abs(slope @ weight @ r) * sigma > 1e-4:
            raise RuntimeError("SNe minimizer did not reach a stationary point")

        # Cross-check the analytic curvature with a five-point stencil on
        # the profiled negative log likelihood, chi-square divided by two.
        step = min(5e-4*max(1., best), 0.005*best)
        check = (-half_chi2(best+2*step) + 16*half_chi2(best+step) - 30*result.fun
                 + 16*half_chi2(best-step) - half_chi2(best-2*step)) / (12*step**2)
        if not np.isclose(check, curvature, rtol=1e-4, atol=0):
            raise RuntimeError("SNe profile curvature disagrees with finite differences")
        return best, sigma

    return fit

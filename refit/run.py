"""Fit mock probes and retain all posterior draws."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import scipy

from .sampling import sample

DATA = Path(__file__).resolve().parents[1] / 'data'
WIDTHS = {"sne": 2, "bao": 4, "cmb": 4}


def fit_draws(draws, fitters):
    """Keep probe failures separate. Cache repeated cosmologies, then
    restore the original order and multiplicity of the draws.
    """
    draws = np.asarray(draws, dtype=float)
    if draws.ndim != 2 or draws.shape[1] != 4 or not len(draws) or not np.isfinite(draws).all():
        raise ValueError("Expected finite (w0, wa, Omega_m, H0) rows")
    unique, ix = np.unique(draws, axis=0, return_inverse=True)
    ix = ix.ravel()
    results = {"draws": draws}
    for key, size in WIDTHS.items():
        fit = fitters[key]
        rows = np.full((len(unique), size), np.nan)
        status = []
        for j, params in enumerate(unique):
            try:
                values = np.asarray(fit(*params), dtype=float)
                if values.shape != (size,):
                    raise TypeError(f"Unexpected {key} result shape {values.shape}")
                if not np.isfinite(values).all() or (values[1::2] <= 0).any():
                    raise ValueError("Nonfinite fit or nonpositive uncertainty")
                rows[j] = values
                status.append("ok")
            except (ValueError, ArithmeticError, np.linalg.LinAlgError, RuntimeError) as exc:
                status.append(f"{type(exc).__name__}: {exc}")
        results[key] = rows[ix]
        results[key + "_status"] = np.asarray(status)[ix]
    return results


def run(chain, out, n=11000, seed=241204430):
    """Run the weighted refit without overwriting the original publication files."""
    from . import bao, cmb, sne

    chain, out = Path(chain), Path(out)
    draws = sample(chain, n=n, seed=seed)
    results = fit_draws(draws, {"sne": sne.make_fitter(DATA), "bao": bao.fit, "cmb": cmb.fit})
    report = {
        "n": n, "seed": seed, "unique": len(np.unique(draws, axis=0)),
        "python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
        "inputs_sha256": {
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in (chain, DATA / "DES-SN5YR_HD.csv", DATA / "STAT+SYS.txt.gz")
        },
        "counts": {},
    }
    for key in WIDTHS:
        reasons, freq = np.unique(results[key + "_status"], return_counts=True)
        report["counts"][key] = {str(s): int(k) for s, k in zip(reasons, freq)}
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "fits.npz", **results)
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report

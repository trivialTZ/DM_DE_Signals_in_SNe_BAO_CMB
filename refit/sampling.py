"""Reproducible posterior draws from the DES24 CosmoSIS PolyChord chain."""

from pathlib import Path

import numpy as np


def sample(path, n=11000, seed=241204430):
    """Return n equally weighted draws of (w0, wa, Omega_m, H0 in km/s/Mpc).

    The raw rows have unequal probability. Use the linear PolyChord weight
    exactly once. Sampling with replacement preserves posterior multiplicities
    and gives random order even when the input file is likelihood ordered.
    """
    for name, value, minimum in (("n", n, 1), ("seed", seed, 0)):
        if (isinstance(value, bool) or not isinstance(value, (int, np.integer))
                or value < minimum):
            raise ValueError(f"{name} must be an integer >= {minimum}")

    # The header identifies both the column order and the convention for h.
    fields = ["cosmological_parameters--" + k for k in ("w", "wa", "omega_m", "h0")]
    fields.append("weight")
    metadata = {}

    def data_lines(stream):
        for line in stream:
            if line.startswith(("#sampler=", "#nsample=")):
                key, value = line[1:].strip().split("=", 1)
                metadata[key] = value
            yield line

    with Path(path).open(encoding="utf-8-sig") as stream:
        header = stream.readline()
        names = header.lstrip("#").split()
        if not header.startswith("#") or any(names.count(k) != 1 for k in fields):
            raise ValueError(f"Expected a CosmoSIS chain header with unique fields {fields}")
        rows = np.loadtxt(data_lines(stream), ndmin=2)
    if not rows.size or rows.shape[1] != len(names):
        raise ValueError("Missing data or inconsistent chain header and row widths")
    if "sampler" in metadata and metadata["sampler"].lower() != "polychord":
        raise ValueError("Expected a PolyChord chain")
    if "nsample" in metadata and int(metadata["nsample"]) != len(rows):
        raise ValueError("Chain row count differs from nsample")

    w0, wa, om, h, weight = rows[:, [names.index(k) for k in fields]].T
    if not np.isfinite(weight).all() or np.any(weight < 0) or weight.max() <= 0:
        raise ValueError("Weights must be finite and nonnegative with positive total")
    if not all(np.isfinite(v).all() for v in (w0, wa, om, h)):
        raise ValueError("Cosmological parameters must be finite")
    if np.any((om <= 0) | (om >= 1) | (h <= 0) | (h >= 2)):
        raise ValueError("Expected DES24 matter fractions and dimensionless h = H0 / 100")

    # Rescale before summing so that normalization also works for large weights.
    p = weight / weight.max()
    p /= p.sum()
    rng = np.random.Generator(np.random.PCG64(seed))
    idx = rng.choice(len(p), size=n, replace=True, p=p)
    return np.column_stack((w0[idx], wa[idx], om[idx], 100.0 * h[idx]))

"""Build the cumulative curves for the interactive display from fits.npz."""
import argparse
import base64
import json
from pathlib import Path

import numpy as np


def mixture(pairs, grid):
    """Sum unit-area Gaussian kernels, one contribution per draw."""
    y = np.zeros_like(grid, dtype=float)
    for start in range(0, len(pairs), 256):
        mu, sigma = pairs[start:start + 256].T[:, :, None]
        y += (np.exp(-0.5 * ((grid - mu) / sigma)**2) / sigma).sum(axis=0)
    return y / np.sqrt(2 * np.pi)


def build(data):
    """Generate frames for a complete run, with no additional selection."""
    draws = data["draws"]
    n = len(draws)
    for name, width in (("sne", 2), ("bao", 4), ("cmb", 4)):
        values = data[name]
        if (values.shape != (n, width) or not np.isfinite(values).all()
                or np.any(values[:, 1::2] <= 0) or np.any(data[name + "_status"] != "ok")):
            raise ValueError(f"Inspect incomplete {name} fits before exporting")
    if n < 1 or not np.isfinite(draws).all():
        raise ValueError("Missing or invalid inputs")

    fits = np.column_stack((data["sne"], data["bao"][:, :2], data["cmb"][:, :2],
                            data["bao"][:, 2:], data["cmb"][:, 2:]))
    # Shorter intervals early in playback let individual fits stay visible.
    counts = np.unique(np.rint(np.geomspace(1, n, 184)).astype(int))
    result = {"counts": counts.tolist(), "points": draws[:, :2].round(5).tolist(),
              "examples": fits[counts-1].round(7).tolist(), "modes": [], "domains": []}

    for lo, hi, columns in ((.2, .45, [0, 2, 4]), (61., 73., [6, 8])):
        grid = np.linspace(lo, hi, 2401)
        totals = np.zeros((len(columns), len(grid)))
        first = 0
        frames = []
        for stop in counts:
            peaks, paths = [], []
            for i, col in enumerate(columns):
                totals[i] += mixture(fits[first:stop, col:col+2], grid)
                y = totals[i]
                k = y.argmax()
                if k == 0 or k == len(y)-1 or y[k] <= 0:
                    raise ValueError("Peak outside display range")
                # Local quadratic interpolation on the full grid.
                offset = 0.5*(y[k-1]-y[k+1])/(y[k-1]-2*y[k]+y[k+1])
                peaks.append(round(float(grid[k] + offset*(grid[1]-grid[0])), 7))
                paths.append(np.rint(y[::10] * (4095/y[k])).astype("<u2").tobytes())
            frames.append([peaks, base64.b64encode(b"".join(paths)).decode("ascii")])
            first = stop
        result["modes"].append(frames)
        result["domains"].append([lo, hi])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fits", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with np.load(args.fits, allow_pickle=False) as data:
        result = build(data)
    payload = json.dumps(result, allow_nan=False, separators=(",", ":"))
    args.output.write_text("// Weighted DES24 refit. See credits.html#ensemble.\n"
                           "window.probeFits=" + payload + ";\n", encoding="utf-8")
    print("Omega_m (SNe, BAO, CMB)", result["modes"][0][-1][0])
    print("H0 (BAO, CMB)", result["modes"][1][-1][0])


if __name__ == "__main__":
    main()

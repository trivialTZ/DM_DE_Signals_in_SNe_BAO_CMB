# Recomputing the Figure 3 ensemble

This directory contains a revised calculation for the interactive [research page](https://trivialtz.github.io/#energy). It computes the separate flat ΛCDM fits to noiseless mock observations in the Figure 3 experiment of [Tang et al. (2025)](https://arxiv.org/abs/2412.04430). The [original notebook and figures](https://github.com/trivialTZ/DM_DE_Signals_in_SNe_BAO_CMB/tree/5c2c0e95fe38ee24d29f0728abc929d908b17a29) remain available. The published Table 2, the ΔH₀ inset and other analyses have not been recomputed here.

## Run the calculation

Use Python 3.10 or later from the repository root. The tests require only the files in this repository. The full ensemble also uses the DES24 PolyChord file `fw0wacdm_planck+SN+eBOSS+3x2pt.txt` from the [external data folder](https://drive.google.com/drive/folders/1AYAAuGNDkOIizO1JJkExIObTxeTr0zRL?usp=sharing). Supply the path to the original text file with its header intact.

```sh
python -m pip install numpy scipy
python -m unittest discover -s tests -v
python -m refit --chain '/path/to/fw0wacdm_planck+SN+eBOSS+3x2pt.txt'
python -m refit.curves refit-output/fits.npz refit-output/fits-data.js
```

The last two cells of [dommbacktowowa.ipynb](../dommbacktowowa.ipynb) also run this calculation independently. Earlier cells and the original multiprocessing workers document exploratory analyses. Use the commands above to regenerate the revised ensemble.

* `summary.json` records the seed, counts, versions and checksums. The [reference run](reference.json) used Python 3.11.8, NumPy 2.4.4 and SciPy 1.17.0.
* `fits.npz` stores the draw order, fit values and status of each probe. The original pickle files are untouched. A failed fit keeps its input and any other successful fits. The command exits with a nonzero status after writing the diagnostics if any probe fails.
* `fits-data.js` contains rounded display coordinates, individual examples and cumulative curves. The exporter requires a complete ensemble. Use the NPZ arrays for numerical analysis.

```python
import numpy as np

with np.load("refit-output/fits.npz", allow_pickle=False) as data:
    w0, wa, om, h0 = data["draws"].T
    om_sne, sigma_om_sne = data["sne"].T
    om_bao, sigma_om_bao, h0_bao, sigma_h0_bao = data["bao"].T
    om_cmb, sigma_om_cmb, h0_cmb, sigma_h0_cmb = data["cmb"].T
    print(np.unique(data["sne_status"], return_counts=True))
```

## Changes and checks

* **Sampling.** The earlier calculation sampled rows uniformly. The revised calculation uses the linear PolyChord weight to draw with replacement, with PCG64 seed 241204430. The 11,000 draws contain 5,808 distinct parameter sets. A repeated draw contributes once per occurrence. We evaluate each distinct input once, then restore its multiplicity and order.
* **Supernovae.** Profiling the additive intercept removes the degeneracy between absolute magnitude and H₀. We minimize over Ωₘ alone. We use all 1,829 DES-SN5YR redshifts and the full covariance, with the diagonal variance from MUERR_FINAL added to the supplied matrix. No independent supernova H₀ estimate is reported. Tests compare the compressed calculation with direct integration and a full covariance solve.
* **BAO.** In the old combined distance-modulus branch, the call generating the Alcock–Paczyński observable passed wₐ in both dark energy argument slots. Both Dᵥ/r_d and F_AP now use the same (w₀, wₐ). The revised fit keeps the seven distance and five anisotropy errors and the diagonal likelihood of the original calculation. We solve for the distance scale at fixed Ωₘ and evaluate the full local Hessian. Tests compare with an independent two-parameter fit.
* **CMB.** The fit uses the two compressed observables (R, ℓ_A), their covariance and the original baryon density. Its local errors come from the whitened Jacobian at the matched solution. Tests compare the observables with the original Astropy integrals.
* **Selection.** The archived calculation discarded all three results together when any one probe failed. This produced a diagonal gap in the retained input plane. A regression test revisits the 318 archived inputs with −0.92 < w₀ < −0.61 and |wₐ + 5.63(1 + w₀) − 0.26| < 0.025. All 318 yield finite fits with all three probes. This diagnostic window was chosen after inspecting the old plot and plays no role in the calculation.

## Reference display

For each probe we sum unit-area Gaussian approximations to the fits and scale the resulting curve to its own maximum. Each Gaussian uses the best fit and local curvature uncertainty for a single mock. These peak locations describe the ensemble of simulated fits. They are distinct from the observed constraints and the single-universe simulations reported in Table 2.

| Peak | Supernovae | BAO | CMB |
| --- | ---: | ---: | ---: |
| Ωₘ | 0.3542 | 0.2964 | 0.3194 |
| H₀ (km s⁻¹ Mpc⁻¹) | — | 67.68 | 66.86 |

All three probes returned valid fits for all 11,000 draws in this run. The calculation changes the sampling, mock generation and numerical fitting together, so a shift relative to the archived figure cannot be attributed to a single change from these peaks alone.

"""BayRNR mode selection with a white-noise level from the analytical package's two integration resolutions."""

import numpy as np
import bayrnr

from core import load_package, get_analytical_h22np


def resolution_noise(package_dir, t0, n_max):
    """|h_40k - h_20k| at ``t0`` (strain), after aligning the two resolutions by an integer sample shift."""
    h = {}
    for res in (20, 40):
        meta, data = load_package(package_dir, resolution=res)
        t, h_modes = get_analytical_h22np(data, meta, n_max=n_max)
        h[res] = h_modes.sum(axis=(0, 1))
    corr = np.fft.ifft(np.fft.fft(h[40]) * np.conj(np.fft.fft(h[20])))
    shift = int(np.argmax(np.abs(corr)))
    shift -= len(corr) if shift > len(corr) // 2 else 0
    return float(np.abs((h[40] - np.roll(h[20], shift))[np.argmin(np.abs(t - t0))]))


def bayrnr_content(t, h, noise_var, t0_grid, n_max, T, num_samples=1000, Mf=1.0, chif=0.0,
                   quantiles=(0.25, 0.5, 0.75), threshold=0.9999, seed=0, fixed_modes=()):
    """Sequential BayRNR selection of (2,2,n,+-), n <= n_max, then a final fit, at each t0.

    Returns (modes_list, bands): bands[q][(n, sign)] is the q-quantile of the decay-corrected |C| (referred to t = 0)
    over t0, NaN where the mode is not selected. ``fixed_modes`` are always in the model (e.g. a custom-frequency
    term (2, 2, Re w, Im w)) and are left out of the bands.
    """
    candidates = [(2, 2, n, s) for n in range(n_max + 1) for s in (1, -1)]
    bands = {q: {(n, s): np.full(len(t0_grid), np.nan) for (_, _, n, s) in candidates} for q in quantiles}
    modes_list = []
    for i, t0 in enumerate(t0_grid):
        print(f"  BayRNR select t0={t0:.1f} [{i + 1}/{len(t0_grid)}]", flush=True)
        sel = bayrnr.select({(2, 2): h}, candidates, t0, T, times=t, Mf=Mf, chif=chif, K=noise_var,
                            modes=list(fixed_modes), spherical_modes=[(2, 2)], candidate_type="sequential",
                            n_max=n_max, threshold=threshold, t0_method="closest", num_samples=num_samples,
                            seed=seed + i, progress_bar=False)
        modes_list.append([tuple(m) for m in sel.modes])
        if sel.fit is None:
            continue
        table = sel.fit.quantiles(quantiles, amplitudes=sel.fit.amplitudes_at(0.0))
        for j, (_, _, n, s) in enumerate(tuple(m) for m in sel.fit.modes):
            if (n, s) in bands[quantiles[0]]:
                for q in quantiles:
                    bands[q][(n, s)][i] = table[float(q)][j]
    return modes_list, bands

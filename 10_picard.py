"""Discrete Picard plot (sigma_i, |u_i^H h|, |u_i^H h|/sigma_i) of the full-mode fit at T0, for the data and for
the constant-amplitude control waveform (table amplitudes).

Prints where the true error |u_i^H r|/sigma_i, r = h - A C_true (C_true from the analytical amplitudes at T0),
overtakes the solution coefficient.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from cases import run
from core import analytical_waveform, mode_set, qnm_frequencies
from plotting import config, save

NAME  = "10_picard"
N_MAX = 7
T_FIT = 100.0
T0    = 20.0    # fitting start time [M] (after the bounce)
Y_LIM = (1e-18, 1e6)
MODES = mode_set(N_MAX)


def picard(t, h, C_true, freqs):
    """(sigma, |u^H h|, |u^H r|/sigma) over [T0, T0 + T_FIT), with r the residual against ``C_true``."""
    w = (t >= T0) & (t < T0 + T_FIT) & np.isfinite(h)
    a = np.exp(-1j * np.outer(t[w] - T0, freqs))
    U, s, _ = np.linalg.svd(a, full_matrices=False)
    return s, np.abs(U.conj().T @ h[w]), np.abs(U.conj().T @ (h[w] - a @ C_true)) / s


def main(case, recompute):
    freqs = qnm_frequencies(MODES)
    t_td, A_td = case.amplitudes(N_MAX)
    i0 = np.argmin(np.abs(t_td - T0))
    rows = [0 if sign == 1 else 1 for (_, _, _, sign) in MODES]
    ns = [n for (_, _, n, _) in MODES]
    A_const = np.nan_to_num(case.constants(N_MAX))
    datasets = {
        "Perturbative" if case.perturbative else "Time-dependent":
            (case.t, case.h, A_td[rows, ns, i0] * np.exp(-1j * freqs * T0), config.color_td),
        "Constant": (*analytical_waveform(case.meta, case.amp, "constant"),
                     A_const[rows, ns] * np.exp(-1j * freqs * T0), config.color_const),
    }

    fig, ax = plt.subplots(figsize=(config.fig_width, config.fig_height))
    fig.set_layout_engine("none")
    fig.subplots_adjust(left=0.19, right=0.97, top=0.95, bottom=0.16)
    for label, (t, h, C_true, color) in datasets.items():
        s, b, err = picard(t, h, C_true, freqs)
        crossing = np.where(err > b / s)[0]
        print(f"  {label:>15}: kappa={s[0] / s[-1]:.2e}  max |u_i^H r|/sigma_i = {err.max():.2e}  "
              f"error exceeds the coefficient at i = {crossing[0] + 1 if len(crossing) else len(s) + 1}")
        idx = np.arange(1, len(s) + 1)
        ax.semilogy(idx, s, color="k", marker="o", ms=2.5, lw=0.8)
        ax.semilogy(idx, b, color=color, marker="s", ms=2.5, lw=0.8, ls="--")
        ax.semilogy(idx, b / s, color=color, marker="v", ms=2.5, lw=0.8, ls="-.")

    ax.set_xlim(0.5, len(s) + 0.5)
    ax.set_ylim(*Y_LIM)
    ax.set_xticks(np.arange(2, len(s) + 1, 2))
    ax.set_xlabel(r"$i$")
    ax.set_ylabel("Magnitude")
    ax.add_artist(ax.legend(handles=[
        Line2D([0], [0], color="k", marker="o", ms=2.5, lw=0.8, label=r"$\sigma_i$"),
        Line2D([0], [0], color="k", marker="s", ms=2.5, lw=0.8, ls="--", label=r"$|u_i^\dagger h|$"),
        Line2D([0], [0], color="k", marker="v", ms=2.5, lw=0.8, ls="-.", label=r"$|u_i^\dagger h| / \sigma_i$"),
    ], loc="lower left", fontsize=6, frameon=False, bbox_to_anchor=(0.01, 0.01)))
    ax.legend(handles=[Line2D([0], [0], color=c, lw=0.9, label=label) for label, (*_, c) in datasets.items()],
              loc="upper right", fontsize=6, frameon=False, bbox_to_anchor=(0.99, 0.99))
    save(fig, NAME, case)


if __name__ == "__main__":
    run(main, __doc__)

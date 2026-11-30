"""Unregularised fits to the constant-amplitude control waveform (table amplitudes from the bounce on).

Default: decay-corrected |C(t0)| against the flat |A_const|. ``--raw``: raw |C(t0)| against |A_const| e^{-gamma t0},
which shows the fit floor directly. Analytical data only (ca, ra; the radial table stops at n = 6).
"""

import sys

import numpy as np
from matplotlib.lines import Line2D

from cases import run
from core import analytical_waveform, mode_set, qnm_frequencies
from fitting import fit_amplitudes
from plotting import config, amplitude_grid, mark_times, save

RAW = "--raw" in sys.argv
if RAW:
    sys.argv.remove("--raw")

NAME       = "15_const_fit" + ("_raw" if RAW else "")
N_MAX      = 7
T_FIT      = 100.0      # truncated by the end of the data (~57 M)
MODES      = mode_set(N_MAX)
X_LIM      = (0.0, 50.0) if RAW else (-10.0, 40.0)
X_LIM_HIGH = X_LIM if RAW else (0, 20)
Y_LIM      = (1e-20, 1e3) if RAW else (1e-3, 1e8)
CONST_LW, FIT_LW = 1.4, 0.8


def main(case, recompute):
    t, h = analytical_waveform(case.meta, case.amp, "constant")
    A_const = case.constants(N_MAX)
    t_bounce = case.times["t_bounce"]
    # Fits start at the bounce: before it the constant-amplitude modes grow exponentially backwards.
    t0_array = np.arange(t_bounce, X_LIM[1], 0.05)
    C = fit_amplitudes(t, h, MODES, t0_array, T_FIT, decay_correct=not RAW)
    gamma = -qnm_frequencies(MODES).imag
    col = {(sign, n): i for i, (_, _, n, sign) in enumerate(MODES)}

    fig, axes, n_groups = amplitude_grid(N_MAX)
    for row, sign in enumerate((1, -1)):
        for c, group in enumerate(n_groups):
            ax = axes[row, c]
            x_lim = X_LIM if c == 0 else X_LIM_HIGH
            for n in group:
                i = col[(sign, n)]
                expected = np.abs(A_const[row, n]) * (np.exp(-gamma[i] * t0_array) if RAW else np.ones_like(t0_array))
                ax.semilogy(t0_array, expected, color=config.colors[n], lw=CONST_LW, label=rf"$n={n}$")
                ax.semilogy(t0_array, C[:, i], color="k", ls="--", lw=FIT_LW, zorder=4)
            mark_times(ax, case.meta)
            ax.set_xlim(*x_lim)
            ax.set_ylim(*Y_LIM)
            if row == 0:
                ax.add_artist(ax.legend(fontsize=7, frameon=False,
                                        loc="upper right" if RAW or c == 0 else "lower right"))
    axes[1, 1].legend(handles=[
        Line2D([0], [0], color="k", lw=CONST_LW,
               label=r"$|\hat{A}_{\rm const}|\,e^{-\gamma t_0}$" if RAW else r"$|\hat{A}_{\rm const}|$"),
        Line2D([0], [0], color="k", ls="--", lw=FIT_LW, label=r"$|C(t_0)|$" if RAW else r"$|\hat{C}(t_0)|$"),
    ], loc="lower left" if RAW else "lower right", fontsize=7)
    save(fig, NAME, case)


if __name__ == "__main__":
    run(main, __doc__, variants=("ca", "ra"))

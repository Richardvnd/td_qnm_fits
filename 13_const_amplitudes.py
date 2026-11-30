"""Analytical TD amplitudes and least-squares fits against the table's constant late-time amplitudes (lines)."""

import numpy as np
from matplotlib.lines import Line2D

from cases import cached, run
from core import mode_set
from fitting import fit_amplitudes
from plotting import config, amplitude_grid, mark_times, save

NAME       = "13_const_amplitudes"
N_MAX      = 7
LAMBDA_REG = 1e-4
T0_ARRAY   = np.arange(-10.0, 40.0, 0.01)
T_FIT      = 100.0
MODES      = mode_set(N_MAX)
X_LIM      = (T0_ARRAY[0], T0_ARRAY[-1])
X_LIM_HIGH = (0, 20)
Y_LIM      = (1e-3, 1e8)
TD_LW, TD_ALPHA, CONST_LW = 1.1, 0.5, 0.6   # TD lines thick and faded, constant levels thin


def plot(case, C):
    t_td, A_td = case.amplitudes(N_MAX)
    A_const = case.constants(N_MAX)
    t_bounce = case.times["t_bounce"]
    col = {(sign, n): i for i, (_, _, n, sign) in enumerate(MODES)}
    fig, axes, n_groups = amplitude_grid(N_MAX)
    for row, sign in enumerate((1, -1)):
        for c, group in enumerate(n_groups):
            ax = axes[row, c]
            x_lim = X_LIM if c == 0 else X_LIM_HIGH
            for n in group:
                color = config.colors[n]
                ax.semilogy(t_td, np.abs(A_td[row, n]), color=color, lw=TD_LW, alpha=TD_ALPHA, label=rf"$n={n}$")
                ax.semilogy(T0_ARRAY, C[:, col[(sign, n)]], color=color, ls=case.fit_ls)
                ax.semilogy([t_bounce, x_lim[1]], [np.abs(A_const[row, n])] * 2, color=color, lw=CONST_LW)
            mark_times(ax, case.meta)
            ax.set_xlim(*x_lim)
            ax.set_ylim(*Y_LIM)
            if row == 0:
                ax.add_artist(ax.legend(fontsize=7, loc="lower right" if c == 1 else "upper left", frameon=False))
    axes[1, 1].legend(handles=[
        Line2D([0], [0], color="k", lw=TD_LW, alpha=TD_ALPHA, label=r"$|\hat{A}(t)|$"),
        Line2D([0], [0], color="k", ls=case.fit_ls, label=r"$|\hat{C}(t_0)|$"),
        Line2D([0], [0], color="k", lw=CONST_LW, label=r"$|\hat{A}_{\rm const}|$"),
    ], loc="lower right", fontsize=8)
    return fig


def main(case, recompute):
    C = cached(f"{NAME}_{case.key}", (N_MAX, LAMBDA_REG, T_FIT, T0_ARRAY.tolist()),
               lambda: fit_amplitudes(case.t, case.h, MODES, T0_ARRAY, T_FIT, lambda_reg=LAMBDA_REG), recompute)
    save(plot(case, C), NAME, case)


if __name__ == "__main__":
    run(main, __doc__)

"""Least-squares amplitudes |C(t0)| of every overtone (dashed: analytical data; dotted: RWZ) against the analytical
time-dependent amplitudes |A(t)| (solid), on a 2x2 grid (co-/counter-rotating; n = 0-3 / 4-7).

Arrows: late-time table constants. A small ridge keeps the 16-mode fit finite.
"""

import numpy as np
from matplotlib.lines import Line2D

from cases import cached, run
from core import mode_set
from fitting import fit_amplitudes
from plotting import config, amplitude_grid, constant_marker_handle, log_ylim, mark_constants, mark_times, save

NAME       = "01_amplitudes"
N_MAX      = 7
LAMBDA_REG = 1e-4
T0_ARRAY   = np.arange(-5.0, 25.0 + 1e-9, 0.01)
T_FIT      = 100.0
MODES      = mode_set(N_MAX)

Y_WINDOW  = 30.0   # y floor: lowest curve between the bounce and this t0 [M]
Y_MAX_LOW = 1e5    # y ceiling of the n = 0-3 column (the n = 4-7 column spans its own curves)
Y_PAD     = 0.1
LW        = 0.65


def plot(case, C):
    t_td, A_td = case.amplitudes(N_MAX)
    A_const = case.constants(N_MAX)
    t_bounce = case.times["t_bounce"]
    col = {(sign, n): i for i, (_, _, n, sign) in enumerate(MODES)}
    fig, axes, n_groups = amplitude_grid(N_MAX, sharey=False)

    for row, sign in enumerate((1, -1)):
        for c, group in enumerate(n_groups):
            ax = axes[row, c]
            for n in group:
                color = config.colors[n]
                ax.semilogy(t_td, np.abs(A_td[row, n]), color=color, lw=LW, label=rf"$n={n}$")
                ax.semilogy(T0_ARRAY, C[:, col[(sign, n)]], color=color, lw=LW, ls=case.fit_ls)
            mark_constants(ax, A_const[row, group], [config.colors[n] for n in group])
            mark_times(ax, case.meta, stable=True)
            ax.set_xlim(T0_ARRAY[0], T0_ARRAY[-1])
            # y floor: lowest curve after the bounce (n = 0-3) or over the whole x range (n = 4-7, so the rise from
            # before the bounce stays visible)
            t_from = t_bounce if c == 0 else T0_ARRAY[0]
            after = lambda t: (t >= t_from) & (t <= Y_WINDOW)
            y_lo, y_hi = log_ylim([np.abs(A_td[row, group])[:, after(t_td)],
                                   C[after(T0_ARRAY)][:, [col[(sign, n)] for n in group]], A_const[row, group]], Y_PAD)
            ax.set_ylim(y_lo, Y_MAX_LOW if c == 0 else y_hi)
            if row == 0:
                ax.add_artist(ax.legend(fontsize=7, loc="upper left", frameon=False))

    axes[1, 1].legend(handles=[
        Line2D([0], [0], color="k", lw=LW, label=r"$|\hat{A}(t)|$"),
        Line2D([0], [0], color="k", lw=LW, ls=case.fit_ls, label=r"$|\hat{C}(t_0)|$"),
        constant_marker_handle(),
    ], loc="upper left", fontsize=7, handlelength=1.8, handletextpad=0.5, labelspacing=0.45, borderaxespad=0.5)
    return fig


def main(case, recompute):
    C = cached(f"{NAME}_{case.key}", (N_MAX, LAMBDA_REG, T_FIT, T0_ARRAY.tolist()),
               lambda: fit_amplitudes(case.t, case.h, MODES, T0_ARRAY, T_FIT, lambda_reg=LAMBDA_REG), recompute)
    save(plot(case, C), NAME, case)


if __name__ == "__main__":
    run(main, __doc__)

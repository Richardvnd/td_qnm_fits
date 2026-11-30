"""Fitted vs analytical amplitude of the n = 0 and n = 1 co-rotating modes as the highest fitted overtone N grows.

Top: |A(t)|, |C(t0)| and the table constant; bottom: |C(t0) - A(t0)|. Vertical lines: light ring, bounce, t_S.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from cases import cached, run
from core import mode_set
from fitting import fit_amplitudes
from plotting import config, log_ylim, mark_times, save

NAME       = "02_mode_stability"
N_MAX      = 7
LAMBDA_REG = 0.0
T0_ARRAY   = np.arange(-20.0, 40.0, 0.5)
T_FIT      = 10.0
PLOT_MODES = [(0, 1), (1, 1)]   # (n, sign): one column each
CONST_COLOR, CONST_ALPHA, CONST_LW = "r", 0.5, 1.5


def plot(case, C_by_nmax):
    t_td, A_td = case.amplitudes(N_MAX)
    A_const = case.constants(N_MAX)
    fig, axes = plt.subplots(2, len(PLOT_MODES), figsize=(config.fig_width_2, config.fig_height), sharex=True,
                             squeeze=False, gridspec_kw={"height_ratios": [2, 1], "hspace": 0.06, "wspace": 0.132})
    fig.set_layout_engine("none")
    fig.subplots_adjust(left=0.08, right=0.985, top=0.95, bottom=0.12)

    in_range = (t_td >= T0_ARRAY[0]) & (t_td <= T0_ARRAY[-1])
    after = T0_ARRAY >= case.times["t_bounce"]
    for col, (n, sign) in enumerate(PLOT_MODES):
        row = 0 if sign == 1 else 1
        A = np.abs(A_td[row, n])
        A_at_t0 = np.interp(T0_ARRAY, t_td, A)
        ax_top, ax_bot = axes[:, col]
        ax_top.semilogy(t_td[in_range], A[in_range], color="k", lw=1.2, zorder=10)
        ax_top.axhline(np.abs(A_const[row, n]), color=CONST_COLOR, alpha=CONST_ALPHA, lw=CONST_LW, zorder=11)
        fits = []
        for ax in (ax_top, ax_bot):   # bounce -> t_S: the amplitudes are still evolving
            ax.axvspan(case.times["t_bounce"], case.times["t_stable"], color="0.9", lw=0, zorder=0)
        for n_max, C in C_by_nmax.items():
            if (n, sign) in C:
                ax_top.semilogy(T0_ARRAY, C[(n, sign)], color=config.colors[n_max], ls=case.fit_ls)
                ax_bot.semilogy(T0_ARRAY, np.abs(C[(n, sign)] - A_at_t0), color=config.colors[n_max])
                fits.append(C[(n, sign)][after])
        # y range: analytical amplitude and the well-behaved (N <= 3) fits after the bounce.
        ax_top.set_ylim(*log_ylim([A[in_range & (t_td >= case.times["t_bounce"])], np.abs(A_const[row, n])]
                                  + fits[:4], 0.3))
        ax_top.text(0.03, 0.95, rf"$n={n}$", transform=ax_top.transAxes, ha="left", va="top", fontsize=9,
                    zorder=20, bbox=dict(facecolor="white", edgecolor="none", pad=1))
        ax_bot.set_xlabel(r"$t_0$ [$M$]")
        for ax in (ax_top, ax_bot):
            mark_times(ax, case.meta, stable=True)
            ax.set_xlim(T0_ARRAY[0], T0_ARRAY[-1])

    axes[0, 0].set_ylabel("Amplitude")
    axes[1, 0].set_ylabel(r"$|\hat{C}_{22n+} - \hat{A}_{22n+}|$")
    # Legends in the empty lower part of the top panels: overtone count N (n = 0 panel), line styles (n = 1 panel,
    # left of the late |A(t)| dip).
    axes[0, 0].legend(handles=[Line2D([0], [0], color=config.colors[n_max], label=rf"$N={n_max}$")
                               for n_max in C_by_nmax],
                      fontsize=6, ncol=3, loc="lower right", columnspacing=0.7, handlelength=1.1, handletextpad=0.4,
                      labelspacing=0.2, borderaxespad=0.3)
    axes[0, 1].legend(handles=[
        Line2D([0], [0], color="k", lw=1.2, label=r"$|\hat{A}(t)|$"),
        Line2D([0], [0], color="k", ls=case.fit_ls, label=r"$|\hat{C}(t_0)|$"),
        Line2D([0], [0], color=CONST_COLOR, alpha=CONST_ALPHA, lw=CONST_LW, label=r"$|\hat{A}_{\rm const}|$"),
    ], fontsize=6, ncol=1, loc="lower left", bbox_to_anchor=(0.54, 0.0), handlelength=1.5, handletextpad=0.4,
                      labelspacing=0.2, borderaxespad=0.3)
    fig.align_ylabels(axes[:, 0])
    return fig


def fit_all(case):
    C_by_nmax = {}
    for n_max in range(N_MAX + 1):
        print(f"  N={n_max}", flush=True)
        modes = mode_set(n_max)
        C = fit_amplitudes(case.t, case.h, modes, T0_ARRAY, T_FIT, lambda_reg=LAMBDA_REG)
        C_by_nmax[n_max] = {(n, sign): C[:, i] for i, (_, _, n, sign) in enumerate(modes)}
    return C_by_nmax


def main(case, recompute):
    C = cached(f"{NAME}_{case.key}", (N_MAX, LAMBDA_REG, T_FIT, T0_ARRAY.tolist()), lambda: fit_all(case), recompute)
    save(plot(case, C), NAME, case)


if __name__ == "__main__":
    run(main, __doc__)

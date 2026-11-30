"""Single-mode test: each analytical overtone waveform fitted with only that mode, for a range of fitting windows T.

Black: analytical |A(t)|; dashed: single-mode fits, one colour per T. Insets: relative residual |C - A| / |A| for
the T = T_MAIN window used in the main text. Analytical data only (ca, ra): RWZ has no per-mode split.
"""

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator

from cases import cached, run
from core import get_analytical_h22np
from fitting import fit_amplitudes
from plotting import config, log_ylim, mark_times, overtone_stack, save

NAME       = "14_single_amplitudes"
LAMBDA_REG = 1e-4
N_MAX      = 7
T0_ARRAY   = np.arange(-10.0, 40.0 + 1e-9, 0.1)
T_LIST     = [1, 5, 10, 15, 20, 50, 100]   # fitting windows [M]
T_MAIN     = 100                            # window of the main-text fits (residual insets)

X_LIM      = (T0_ARRAY[0], T0_ARRAY[-1])   # top block (n = 0..3)
X_LIM_HIGH = (0, 20.0)                      # bottom block (n = 4..7)
Y_LOG_PAD  = 0.3    # log-range padding of the n = 0, 1 rows
INSET_LOW  = [0.6, 0.08, 0.38, 0.4]   # residual inset, axes fraction (bottom right)
INSET_HIGH = [0.6, 0.52, 0.38, 0.4]   # top right, for counter-rotating n = 0


def fit_all(case):
    """C[T][p, n] = |C(t0)| of the single-mode fit of mode (n, sign_p) with window T."""
    t, h_modes = get_analytical_h22np(case.amp, case.meta, n_max=N_MAX)
    return {T: np.array([[fit_amplitudes(t, h_modes[p, n], [(2, 2, n, sign)], T0_ARRAY, T,
                                         lambda_reg=LAMBDA_REG)[:, 0]
                          for n in range(N_MAX + 1)] for p, sign in enumerate((1, -1))])
            for T in T_LIST}


def main(case, recompute):
    C = cached(f"{NAME}_{case.key}", (N_MAX, LAMBDA_REG, T_LIST, T0_ARRAY.tolist()), lambda: fit_all(case),
               recompute)
    t_td, A_td = case.amplitudes(N_MAX)
    colors = dict(zip(T_LIST, config.colors2(len(T_LIST))))

    fig, axes, grid_row, mid = overtone_stack(N_MAX, bottom=0.10)
    fig.set_size_inches(fig.get_figwidth(), fig.get_figheight() * 1.15)

    for n in range(N_MAX + 1):
        xlim = X_LIM if n < mid else X_LIM_HIGH
        mask_td = (t_td >= xlim[0]) & (t_td <= xlim[1])
        mask_t0 = (T0_ARRAY >= xlim[0]) & (T0_ARRAY <= xlim[1])
        row_ylim = log_ylim([np.abs(A_td[p, n])[mask_td] for p in (0, 1)]
                            + [C[T][p, n][mask_t0] for T in T_LIST for p in (0, 1)],
                            Y_LOG_PAD if n in (0, 1) else 0.0)

        for col in range(2):
            ax = axes[grid_row(n), col]
            A = np.abs(A_td[col, n])
            ax.semilogy(t_td[mask_td], A[mask_td], color="k", lw=0.6)
            for T in T_LIST:
                ax.semilogy(T0_ARRAY, C[T][col, n], color=colors[T], lw=0.6, ls="--")

            A_t0 = np.interp(T0_ARRAY, t_td, A)
            inset = ax.inset_axes(INSET_HIGH if (n, col) == (0, 1) else INSET_LOW)
            inset.semilogy(T0_ARRAY[mask_t0], (np.abs(C[T_MAIN][col, n] - A_t0) / A_t0)[mask_t0],
                           color=colors[T_MAIN], lw=0.5)
            mark_times(inset, case.meta, stable=True, lw=0.4)
            inset.set_xlim(*xlim)
            inset.yaxis.set_major_locator(LogLocator(base=10.0, numticks=3))
            inset.tick_params(labelbottom=False, labelsize=5, length=1.5)

            mark_times(ax, case.meta, stable=True, lw=0.5)
            ax.set_xlim(*xlim)
            # Drop the left column's last tick so it does not run into the right column's first.
            ax.set_xticks(np.arange(xlim[0], xlim[1] + (5 if col else 0) - 1e-9, 5))
            ax.set_ylim(*row_ylim)
            ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=4))
            ax.text(0.06, 0.94, rf"$n={n}$", transform=ax.transAxes, va="top", ha="left")
            if col == 0:
                ax.set_ylabel(r"$|\hat{C}|$")
            else:
                ax.tick_params(labelleft=False)
            if n not in (mid - 1, N_MAX):
                ax.tick_params(labelbottom=False)

    axes[0, 0].set_title("Co-rotating")
    axes[0, 1].set_title("Counter-rotating")
    for col in range(2):
        axes[grid_row(N_MAX), col].set_xlabel(r"$t_0$ [$M$]")
    fig.legend(handles=[Line2D([0], [0], color=colors[T], ls="--", lw=1.2, label=rf"$T={T}\,M$") for T in T_LIST]
               + [Line2D([0], [0], color="k", lw=1.0, label=r"$|\hat{A}(t)|$")],
               loc="lower center", ncol=4, fontsize=6, frameon=False, bbox_to_anchor=(0.56, -0.005))
    save(fig, NAME, case)


if __name__ == "__main__":
    run(main, __doc__, variants=("ca", "ra"))

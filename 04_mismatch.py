"""Mismatch vs t0 for overtones n <= N (co-rotating; both branches for radial infall, which excites them equally): dynamical, constant and least-squares models.

Solid: analytical model with its true time-dependent amplitudes, sum_n A_n(t) e^{-i w_n t} (no free parameters);
dashed: constant late-time (table) amplitudes; dotted: least-squares fit. The analytical amplitudes end at T_END_SAFE,
so the data are cut there and every window is [t0, min(t0 + T, T_END_SAFE)].
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from cases import cached, run
from core import T_END_SAFE, analytical_dynamical_mismatch_sweep, table_constant_mismatch_sweep, mode_set
from fitting import ls_mismatch_sweep
from plotting import config, mark_times, save

NAME     = "04_mismatch"
N_MAX    = 7
T0_ARRAY = np.arange(0.0, 35.0 + 1e-9, 0.1)
T_FIT    = 100.0   # nominal; windows are cut at T_END_SAFE


def sweeps(case, include_retro=None):
    include_retro = case.radial if include_retro is None else include_retro
    keep = case.t <= T_END_SAFE
    t, h = case.t[keep], case.h[keep]
    A_const = case.constants(N_MAX)
    out = {"ls": [], "dyn": [], "const": []}
    for n_max in range(N_MAX + 1):
        print(f"  N={n_max}", flush=True)
        modes = mode_set(n_max, include_retro=include_retro)
        out["ls"].append(ls_mismatch_sweep(t, h, T0_ARRAY, modes, T_FIT))
        out["dyn"].append(analytical_dynamical_mismatch_sweep(t, h, T0_ARRAY, case.amp, case.meta, modes, T_FIT))
        out["const"].append(table_constant_mismatch_sweep(t, h, T0_ARRAY, A_const, modes, T_FIT))
    return out


def plot(case, mm):
    fig, ax = plt.subplots(figsize=(config.fig_width, config.fig_height))
    fig.set_layout_engine("none")
    fig.subplots_adjust(left=0.09, right=0.98, top=0.97, bottom=0.14)
    for n_max in range(N_MAX + 1):
        color = config.colors[n_max]
        ax.semilogy(T0_ARRAY, mm["ls"][n_max], color=color, ls=":")
        ax.semilogy(T0_ARRAY, mm["dyn"][n_max], color=color, ls="-")
        ax.semilogy(T0_ARRAY, mm["const"][n_max], color=color, ls="--")
    mark_times(ax, case.meta, stable=True)
    ax.add_artist(ax.legend(handles=[Line2D([0], [0], color=config.colors[n], label=rf"$N={n}$")
                                     for n in range(N_MAX + 1)], fontsize=7, ncol=3, loc="upper right"))
    ax.legend(handles=[Line2D([0], [0], color="k", label="Dynamical"),
                       Line2D([0], [0], color="k", ls="--", label="Constant"),
                       Line2D([0], [0], color="k", ls=":", label="Least-squares")],
              loc="upper right", bbox_to_anchor=(1.0, 0.72), fontsize=7)
    ax.set_xlabel(r"$t_0$ [$M$]")
    ax.set_ylabel("Mismatch")
    ax.set_xlim(T0_ARRAY[0], T0_ARRAY[-1])
    ax.set_ylim(1e-7, 10)
    return fig


def main(case, recompute):
    mm = cached(f"{NAME}_{case.key}", (N_MAX, T_FIT, T0_ARRAY.tolist(), case.radial), 
                lambda: sweeps(case), recompute)
    for t0 in (5, 10, 20, 30):
        i = np.argmin(np.abs(T0_ARRAY - t0))
        print(f"  t0={t0}: N={N_MAX} mismatch  LS {mm['ls'][-1][i]:.2e}  dynamical {mm['dyn'][-1][i]:.2e}"
              f"  constant {mm['const'][-1][i]:.2e}")
    save(plot(case, mm), NAME, case)


if __name__ == "__main__":
    run(main, __doc__)

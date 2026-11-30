"""Condition number of the ridge problem vs highest overtone N, for each lambda^2 (quasi-circular analytical grid).

kappa = sqrt((sigma_max^2 + lambda^2) / (sigma_min^2 + lambda^2)); ridge caps it near sigma_max/lambda. The design
matrix depends only on the sample times, so there is one figure (no data variants).
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from cases import load_case
from core import mode_set, qnm_frequencies
from plotting import config, lambda_label, save

NAME        = "11_condition_number"
N_MAX       = 7
T_FIT       = 100.0
T0          = 20.0
LAMBDA_LIST = [0.0, 1e-6, 1e-4, 1e-2]   # lambda^2, as in 09_amplitudes_reg.py
Y_LIM       = (1e0, 1e10)


def main():
    case = load_case("ca")
    tt = case.t[(case.t >= T0) & (case.t < T0 + T_FIT)]
    print(f"{'modes':>6} {'sig_max':>10} {'sig_min':>10} | " + "".join(f"{'lam2=%g' % l:>12}" for l in LAMBDA_LIST))
    kappas = []
    for n_max in range(N_MAX + 1):
        s = np.linalg.svd(np.exp(-1j * np.outer(tt - T0, qnm_frequencies(mode_set(n_max)))), compute_uv=False)
        kappas.append([np.sqrt((s[0] ** 2 + lam) / (s[-1] ** 2 + lam)) for lam in LAMBDA_LIST])
        print(f"{2 * (n_max + 1):>6} {s[0]:10.3e} {s[-1]:10.3e} | " + "".join(f"{k:12.3e}" for k in kappas[-1]))
    kappas = np.array(kappas)

    colors = config.colors2(len(LAMBDA_LIST))
    fig, ax = plt.subplots(figsize=(config.fig_width, config.fig_height))
    fig.set_layout_engine("none")
    fig.subplots_adjust(left=0.19, right=0.97, top=0.95, bottom=0.16)
    for i in range(len(LAMBDA_LIST)):
        ax.semilogy(np.arange(N_MAX + 1), kappas[:, i], color=colors[i], marker="o", ms=2.5, lw=0.9)
    ax.set_xlim(-0.6, N_MAX + 0.6)
    ax.set_ylim(*Y_LIM)
    ax.set_xticks(np.arange(N_MAX + 1))
    ax.set_xlabel(r"$N$")
    ax.set_ylabel(r"$\kappa_{\lambda}$")
    ax.legend(handles=[Line2D([0], [0], color=c, lw=0.9, label=lambda_label(lam)) for c, lam in zip(colors, LAMBDA_LIST)],
              loc="upper left", ncol=2, fontsize=6, frameon=False, bbox_to_anchor=(0.01, 0.99))
    save(fig, NAME)


if __name__ == "__main__":
    main()

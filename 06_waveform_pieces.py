"""|Re h22| of the table pieces against the data: constant-amplitude QNM sum, redshift sum, their total.

h_const = sum_n A_const,n e^{-i w_n t};  h_red = sum_n A_red,n(t) e^{-i w_n t} = (sum_n Red_n) e^{-t/4},
since A_red,n(t) = Red_n e^{(i w_n - 1/4) t}. Table pieces are drawn from the bounce. The radial table has no
redshift column (and n <= 6), so its figures show the constant piece only.
"""

import numpy as np
import matplotlib.pyplot as plt

from cases import run
from core import analytical_waveform, qnm_frequencies, mode_set
from plotting import config, mark_times, save

NAME  = "06_waveform_pieces"
N_MAX = 7
X_LIM = (-10.0, 57.0)
Y_LIM = (1e-7, 10.0)


def main(case, recompute):
    t, h_td = analytical_waveform(case.meta, case.amp)
    post = t >= case.times["t_bounce"]
    modes = mode_set(N_MAX)
    A_c = case.constants(N_MAX)
    h_const = sum(np.nan_to_num(A_c[0 if s == 1 else 1, n]) * np.exp(-1j * w * t)
                  for (_, _, n, s), w in zip(modes, qnm_frequencies(modes)))

    fig, ax = plt.subplots(figsize=(config.fig_width_2, config.fig_height))
    if case.perturbative:
        ax.semilogy(case.t, np.abs(case.h.real), color="0.65", lw=2.2, label="RWZ")
    ax.semilogy(t, np.abs(h_td.real), color="k", lw=0.9, label=r"analytical, $\hat A(t)$")
    ax.semilogy(t[post], np.abs(h_const[post].real), color="r", lw=0.9, label="constant amplitudes")
    if not case.radial:
        h_red = np.nansum(case.constants(N_MAX, "redshift")) * np.exp(-t / 4)
        ax.semilogy(t[post], np.abs(h_red[post].real), color="#7b3294", lw=1.2, label="redshift modes")
        ax.semilogy(t[post], np.abs((h_const + h_red)[post].real), color="C1", lw=0.9, ls="--",
                    label="constant + redshift")
    mark_times(ax, case.meta)
    ax.set_xlim(*X_LIM)
    ax.set_ylim(*Y_LIM)
    ax.set_xlabel(r"$t$ [$M$]")
    ax.set_ylabel(r"$|{\rm Re}\, h_{22}|$")
    ax.legend(fontsize=7, loc="lower left", frameon=False)
    save(fig, NAME, case)


if __name__ == "__main__":
    run(main, __doc__)

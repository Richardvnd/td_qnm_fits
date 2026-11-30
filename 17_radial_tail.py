"""Radial infall (quasi-circular: 16_). Low-overtone (n <= 2) fits, T = 100 M, no ridge. Every radial figure fits the
news, one time derivative of the strain (np.gradient; it removes the NR memory offset, see 08_), and converts the
amplitudes back to strain, C_h = C_news / |w|. Co-rotating modes only (the counter-rotating ones are identical for
radial infall). One figure per variant:

Analytical data (ra): fits with an extra term A e^{-kappa t}, kappa = 1/(4M), against the same fits without it
(faint).
RWZ data (rp): fits to RWZ minus its tail against the raw RWZ (faint). The tail is a discretised branch cut,
14 real decaying exponentials (rates 1e-3 to 1), fitted through the rational QNM filter from t_S and subtracted
unfiltered (tail.fit_exp_tail, envelope weights since the filtered news crosses zero); the RWZ glitches near 100 M
and 205 M are excluded from the tail fit.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from cases import cached, run
from core import mode_set, qnm_frequencies
from fitting import fit_amplitudes
from plotting import LOW_LW, config, constant_marker_handle, mark_constants, mark_times, save
from tail import fit_exp_tail

NAME         = "17_radial_tail"
N_MAX        = 2
T0_ARRAY     = np.arange(-10.0, 39.0 + 1e-9, 0.05)
T_FIT        = 100.0
KAPPA        = 0.25                # horizon surface gravity 1/(4M): the redshift decay rate
MODES        = mode_set(N_MAX)
FILTER_MODES = mode_set(7)         # every (2,2,n,+-) overtone is removed when isolating the tail
Y_LIM        = (1e-1, 1e3)
FAINT_ALPHA  = 0.4
GLITCHES     = ((95.0, 105.0), (190.0, 240.0))   # [M] numerical glitches in the ID10 RWZ data
ENVELOPE     = 20.0                              # [M] tail-fit weight window


def news(case):
    return np.gradient(case.h, case.t)


def corrected_fits(case):
    """(fits with the correction, fits without), co-rotating columns n = 0..N_MAX."""
    d = news(case)
    conv = np.abs(qnm_frequencies(MODES))[:N_MAX + 1]
    raw = fit_amplitudes(case.t, d, MODES, T0_ARRAY, T_FIT)
    if case.perturbative:
        tail, rms = fit_exp_tail(case.t, d, qnm_frequencies(FILTER_MODES), t_on=case.times["t_stable"],
                                 glitch=GLITCHES, envelope=ENVELOPE)
        print(f"  tail fit: relative rms through the filter = {rms:.1e}")
        corr = fit_amplitudes(case.t, d - tail, MODES, T0_ARRAY, T_FIT)
    else:
        freqs = np.append(qnm_frequencies(MODES), -1j * KAPPA)
        corr = fit_amplitudes(case.t, d, MODES, T0_ARRAY, T_FIT, frequencies=freqs)[:, :-1]
    return corr[:, :N_MAX + 1] / conv, raw[:, :N_MAX + 1] / conv


def plot(case, corr, raw):
    fig, ax = plt.subplots(figsize=(config.fig_width, config.fig_height * 1.05))
    fig.set_layout_engine("none")
    fig.subplots_adjust(left=0.15, right=0.95, top=0.97, bottom=0.17)
    t_td, A_td = case.amplitudes(N_MAX)
    keep = (t_td >= T0_ARRAY[0]) & (t_td <= T0_ARRAY[-1])
    for n in range(N_MAX + 1):
        color = config.colors[n]
        ax.semilogy(t_td[keep], np.abs(A_td[0, n])[keep], color=color, lw=LOW_LW, label=rf"$n={n}$")
        ax.semilogy(T0_ARRAY, corr[:, n], color=color, lw=LOW_LW, ls=case.fit_ls)
        ax.semilogy(T0_ARRAY, raw[:, n], color=color, lw=LOW_LW, ls=case.fit_ls, alpha=FAINT_ALPHA)
    mark_constants(ax, case.constants(N_MAX)[0], [config.colors[n] for n in range(N_MAX + 1)])
    mark_times(ax, case.meta, stable=True)
    ax.set_xlim(T0_ARRAY[0], T0_ARRAY[-1])
    ax.set_ylim(*Y_LIM)
    ax.set_xlabel(r"$t_0$ [$M$]")
    ax.set_ylabel("Co-rotating amplitude")
    good, bad = ("No tail", "Tail") if case.perturbative else \
        (r"with $\mathcal{A}e^{-\kappa t}$", r"without $\mathcal{A}e^{-\kappa t}$")
    ax.add_artist(ax.legend(loc="upper left", fontsize=7, handlelength=1.5, labelspacing=0.3))
    ax.add_artist(ax.legend(handles=[
        Line2D([0], [0], color="k", lw=LOW_LW, label=r"$|\hat{A}(t)|$"),
        Line2D([0], [0], color="k", lw=LOW_LW, ls=case.fit_ls, label=r"$|\hat{C}(t_0)|$"),
        constant_marker_handle()], loc="upper right", fontsize=7, handlelength=1.5, labelspacing=0.3))
    ax.legend(handles=[Line2D([0], [0], color="k", lw=LOW_LW, ls=case.fit_ls, label=good),
                       Line2D([0], [0], color="k", lw=LOW_LW, ls=case.fit_ls, alpha=FAINT_ALPHA, label=bad)],
              loc="lower right", fontsize=7, handlelength=1.5, labelspacing=0.3, borderaxespad=0.3)
    return fig


def main(case, recompute):
    settings = (N_MAX, T_FIT, T0_ARRAY.tolist())
    corr, raw = cached(f"{NAME}_{case.key}", settings + (("news", "exp", 14, "tS", ENVELOPE, GLITCHES)
                                                         if case.perturbative else ("news", KAPPA)),
                       lambda: corrected_fits(case), recompute)
    save(plot(case, corr, raw), NAME, case)


if __name__ == "__main__":
    run(main, __doc__, variants=("ra", "rp"))

"""Radial infall: fitted amplitudes for NR (SXS:BBH:3991, head-on collision, dash-dot) and RWZ (dotted) against the
analytical time-dependent amplitudes (solid). Same style as 07_kerr_NR: n <= N_MAX, T = 100 M, no ridge.

As in every radial figure, the news (one time derivative of the strain, np.gradient) is fitted and converted back to
strain amplitudes, C_h = C_news / |w|; the derivative also removes the NR memory offset.
Tail removal: the RWZ news tail is fitted through the rational QNM filter as a discretised branch cut
(tail.fit_exp_tail, as in 17_radial_tail) and subtracted. SXS:BBH:3991 is one of the large-domain runs of
arXiv:2412.06887; its filtered news matches the RWZ one to a few per cent up to ~30 M (normalised by the peak), but
its own tail cannot be fitted reliably, so the RWZ tail is transferred: scaled by the complex ratio of the news peaks
and subtracted.

RWZ is in the units of the analytical amplitudes; the NR fits are scaled so that the (2,2,0,+) amplitude matches RWZ
at NORM_T0. Co- and counter-rotating amplitudes are identical for a head-on collision, so only the co-rotating modes
are shown (both are fitted). Arrows: late-time constant amplitudes from the ID10 table. Vertical lines: light ring,
bounce, t_S.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from cases import cached, load_case
from core import load_sxs_data, mode_set, qnm_frequencies
from fitting import fit_amplitudes
from plotting import config, constant_marker_handle, mark_constants, mark_times, save
from tail import fit_exp_tail

NAME        = "08_radial_NR"
SXS_ID      = "SXS:BBH:3991"
N_MAX       = 2
T0_ARRAY    = np.arange(-10.0, 39.0 + 1e-9, 0.1)
T_FIT       = 100.0
NORM_T0     = 10.0                              # [M] NR (2,2,0,+) matched to RWZ here
GLITCHES    = ((95.0, 105.0), (190.0, 240.0))   # [M] numerical glitches in the ID10 RWZ data
ENVELOPE    = 20.0                              # [M] tail-fit weight window
MODES       = mode_set(N_MAX)
Y_LIM       = (2e-2, 1e3)
LW          = 0.65


def fits():
    """(C_rwz, C_nr, C_nr_raw), strain units: RWZ news minus its tail; NR news minus the transferred RWZ tail; NR raw."""
    case = load_case("rp")
    d = np.gradient(case.h, case.t)
    tail, rms = fit_exp_tail(case.t, d, qnm_frequencies(mode_set(7)), t_on=case.times["t_stable"], glitch=GLITCHES,
                             envelope=ENVELOPE)
    print(f"  RWZ tail fit: relative rms through the filter = {rms:.1e}")
    C_rwz = fit_amplitudes(case.t, d - tail, MODES, T0_ARRAY, T_FIT) / np.abs(qnm_frequencies(MODES))
    print(f"Loading {SXS_ID}...", flush=True)
    t, h, Mf, chif = load_sxs_data(SXS_ID)
    dn = np.gradient(h, t)
    scale = dn[np.argmax(np.abs(dn))] / d[np.argmax(np.abs(d))]
    tail_nr = scale * (np.interp(t, case.t, tail.real) + 1j * np.interp(t, case.t, tail.imag))
    conv = np.abs(qnm_frequencies(MODES, chif, Mf))
    C_nr = fit_amplitudes(t, dn - tail_nr, MODES, T0_ARRAY, T_FIT, Mf=Mf, chif=chif) / conv
    C_raw = fit_amplitudes(t, dn, MODES, T0_ARRAY, T_FIT, Mf=Mf, chif=chif) / conv
    return C_rwz, C_nr, C_raw


def plot(case, C_nr, C_rwz):
    t_td, A_td = case.amplitudes(N_MAX)
    A_const = case.constants(N_MAX)
    fig, ax = plt.subplots(figsize=(config.fig_width, config.fig_height * 1.05))
    fig.set_layout_engine("none")
    fig.subplots_adjust(left=0.17, right=0.94, top=0.97, bottom=0.17)
    in_range = (t_td >= T0_ARRAY[0]) & (t_td <= T0_ARRAY[-1])
    for n in range(N_MAX + 1):
        color = config.colors[n]
        ax.semilogy(t_td[in_range], np.abs(A_td[0, n])[in_range], color=color, lw=LW, label=rf"$n={n}$")
        ax.semilogy(T0_ARRAY, C_nr[:, n], color=color, lw=LW, ls="-.")
        ax.semilogy(T0_ARRAY, C_rwz[:, n], color=color, lw=LW, ls=":")
    mark_constants(ax, A_const[0], [config.colors[n] for n in range(N_MAX + 1)])
    mark_times(ax, case.meta, stable=True)
    ax.set_xlim(T0_ARRAY[0], T0_ARRAY[-1])
    ax.set_ylim(*Y_LIM)
    ax.set_xlabel(r"$t_0$ [$M$]")
    ax.set_ylabel("Co-rotating\nAmplitude")
    ax.add_artist(ax.legend(loc="upper left", fontsize=7, handlelength=1.5, labelspacing=0.3))
    ax.legend(handles=[
        Line2D([0], [0], color="k", lw=LW, label=r"$|\hat{A}(t)|$"),
        Line2D([0], [0], color="k", lw=LW, ls="-.", label=r"NR $-$ tail"),
        Line2D([0], [0], color="k", lw=LW, ls=":", label=r"RWZ $-$ tail"),
        constant_marker_handle(),
    ], loc="lower right", ncol=2, fontsize=7, columnspacing=0.8, handlelength=1.5, handletextpad=0.4,
       borderaxespad=0.2)
    return fig


def main():
    C_rwz, C_nr, _ = cached(f"{NAME}_news_tail", (N_MAX, T_FIT, T0_ARRAY.tolist(), SXS_ID, "exp14", "tS", ENVELOPE, GLITCHES),
                                fits)
    i = np.argmin(np.abs(T0_ARRAY - NORM_T0))
    C_nr = C_nr * C_rwz[i, 0] / C_nr[i, 0]
    save(plot(load_case("ra"), C_nr, C_rwz), NAME)


if __name__ == "__main__":
    main()

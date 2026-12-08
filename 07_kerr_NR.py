"""Fitted amplitudes for NR (SXS:BBH:0305, dash-dot) and Teukode (dotted), (2,2,0,+) = 1 at NORM_T0.

Times in remnant-mass units for both (NR t / M_f; the Teukode background is the remnant).

Single panel, prograde (2,2,n) for n <= N_MAX plus (3,2,0,+), which enters the (2,2) channel through
spheroidal-spherical mixing (grey). Both fits use h22 only and no retrograde modes: those are not excited
(constant amplitudes 1e-5 to 1e-2 of (2,2,0)), and fitting them inflates the NR (2,2,2,+) amplitude
(test_scripts/fig7_mode_content.py).

Variants (python 07_kerr_NR.py [variant]; default: the paper figure, figs/07_kerr_NR.pdf):
    retro           + (2,2,n,-) for n <= N_MAX, shown in a second (retrograde) panel  -> figs/07_kerr_NR_retro.pdf
    retro_420_520   retro + (4,2,0,+) and (5,2,0,+) (mixing, like (3,2,0))            -> figs/07_kerr_NR_retro_420_520.pdf

Arrows: constant amplitudes of a Kerr quasi-circular inspiral (core.KERR_QC_AMPS, light ring at u = -5.01251 M),
referred to Teukode t = 0 through the light-ring time (core.kerr_constant_amplitudes).
Vertical line: oblate bounce time of Arnaudo & Withers (arXiv:2611.03791, see kerr_bounce.py), placed on the
Teukode axis through the Della Rocca light-ring time (core.KERR_LR_DELTA, shifted to this frame).
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator

from core import load_teukode_data, load_sxs_data, mode_set, kerr_constant_amplitudes, KERR_LR_DELTA
from kerr_bounce import bounce_minus_light_ring
from fitting import fit_amplitudes
from plotting import config, mark_constants, constant_marker_handle, save, TIME_MARKER_STYLE

# ── Configuration ──────────────────────────────────────────────────────────────
SXS_ID        = "SXS:BBH:0305"
TEUK_DIR      = "data_all"   # private Teukode waveform
TEUK_CHIF     = 0.6921
TEUK_MF       = 1.0
TEUK_T_SHIFT  = 6.5        # [M] Teukode t = 0 sits TEUK_T_SHIFT after its strain peak (best match to the NR
                           # n=1,2 ratios in M_f units, 6.3-6.9 by window; test_scripts/shift_noretro.py)
LAMBDA_REG    = 0 #1e-4
N_MAX         = 2
T0_ARRAY      = np.arange(-10.0, 39.0 + 1e-9, 0.1)
T_FIT         = 100.0
INCLUDE_RETRO = False

NORM_T0 = 10.0   # [M] normalise (2,2,0,+) amplitude to 1 at this t0

# KERR_LR_DELTA was calibrated in the TEUK_T_SHIFT = 6 frame; re-express it in this one.
EXC_FRAME_SHIFT = 6.0
DELTA = KERR_LR_DELTA - (EXC_FRAME_SHIFT - TEUK_T_SHIFT)

# Bounce times on the Teukode axis: the light ring of arXiv:2512.07959 (a = 0.68, the spin of their Fig. 2 that
# the Teukode waveform was aligned to) sits at t = -DELTA; u_B - u_LR for the same a = 0.68 ISCO plunge.
BOUNCE_SPIN = 0.68
_DU = bounce_minus_light_ring(BOUNCE_SPIN)
T_BOUNCE = -DELTA + _DU["oblate"]   # [M]
T_BOUNCE_RETRO = -DELTA + _DU["prolate"]   # [M] prolate bounce, for the retrograde panel of the variants

X_LIM = (T0_ARRAY[0], T0_ARRAY[-1])
Y_LIM = (5e-3, 3e3)   # top extended to leave room for the legend
Y_LIM_420_520 = (3e-4, 3e4)   # (5,2,0) constant is 7e-4; top leaves room for the legend
Y_LIM_RETRO = (3e-6, 3e4)     # retrograde constants are 7e-6 to 2e-2; NR (2,2,2,-) reaches ~300
LEGEND_GAP = 0.3      # [M] legend starts this far right of the bounce line

MODE_320 = (3, 2, 0, 1)   # mixes into the (2,2) channel; fitted alongside the (2,2,n) overtones
MODE_420, MODE_520 = (4, 2, 0, 1), (5, 2, 0, 1)
MODES = mode_set(N_MAX, INCLUDE_RETRO) + [MODE_320]
COLOR_320 = "0.35"
GREY = {MODE_320: COLOR_320, MODE_420: "0.55", MODE_520: "0.75"}
VARIANTS = {
    "":              MODES,
    "retro":         mode_set(N_MAX, True) + [MODE_320],
    "retro_420_520": mode_set(N_MAX, True) + [MODE_320, MODE_420, MODE_520],
}


def mode_style(mode):
    if mode[0] == 2:
        return config.colors[mode[2]], rf"$n={mode[2]}$"
    return GREY[mode], rf"$({mode[0]},{mode[1]},{mode[2]})$"


def _draw_modes(ax, t0_array, C_nr, C_teuk, A_exc, modes, sign):
    shown = [mode for mode in modes if mode[3] == sign]
    for mode in shown:
        idx = modes.index(mode)
        color, label = mode_style(mode)
        ax.semilogy(t0_array, C_nr[:, idx], color=color, ls="-.", label=label)
        ax.semilogy(t0_array, C_teuk[:, idx], color=color, ls=":")
    mark_constants(ax, [A_exc[mode] for mode in shown], [mode_style(mode)[0] for mode in shown])
    ax.set_xlim(*X_LIM)
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=20))   # a label on every decade


def plot_amplitudes(t0_array, C_nr, C_teuk, A_exc, modes):
    """NR (dash-dot) vs Teukode (dotted) amplitudes; constant amplitudes as arrows. Prograde only, or prograde and
    retrograde panels when retrograde modes are fitted."""
    retro = any(mode[3] == -1 for mode in modes)
    if retro:
        fig, (ax, ax_r) = plt.subplots(2, 1, figsize=(config.fig_width, config.fig_height * 1.9), sharex=True,
                                       gridspec_kw={"hspace": 0.08})
        fig.set_layout_engine("none")
        fig.subplots_adjust(left=0.17, right=0.94, top=0.98, bottom=0.09)
    else:
        fig, ax = plt.subplots(figsize=(config.fig_width, config.fig_height))
        fig.set_layout_engine("none")
        fig.subplots_adjust(left=0.15, right=0.94, top=0.97, bottom=0.17)

    _draw_modes(ax, t0_array, C_nr, C_teuk, A_exc, modes, 1)
    ax.axvline(T_BOUNCE, color=config.color_bounce, **TIME_MARKER_STYLE)
    ax.set_ylim(*(Y_LIM_420_520 if MODE_520 in modes else (Y_LIM[0], 3e4) if retro else Y_LIM))
    if retro:
        _draw_modes(ax_r, t0_array, C_nr, C_teuk, A_exc, modes, -1)
        ax_r.axvline(T_BOUNCE_RETRO, color=config.color_bounce, **TIME_MARKER_STYLE)
        ax_r.set_ylim(*Y_LIM_RETRO)
        ax_r.legend(loc="upper left", bbox_to_anchor=(T_BOUNCE_RETRO + LEGEND_GAP, 1.0),
                    bbox_transform=ax_r.get_xaxis_transform(), fontsize=7, ncol=2, handlelength=1.6,
                    labelspacing=0.3, columnspacing=0.6, handletextpad=0.5)
        ax.set_ylabel("Prograde\n" + r"$|\hat{C}|$")
        ax_r.set_ylabel("Retrograde\n" + r"$|\hat{C}|$")
        ax_r.set_xlabel(r"$t_0$ [$M$]")
        fig.align_ylabels((ax, ax_r))
    else:
        ax.set_xlabel(r"$t_0$ [$M$]")
        ax.set_ylabel(r"$|\hat{C}|$")

    # Mode legend just right of the bounce line, line-style legend directly below it.
    kw = dict(loc="upper left", bbox_transform=ax.get_xaxis_transform(), fontsize=7, handlelength=1.6,
              labelspacing=0.3, columnspacing=0.6, handletextpad=0.5)
    modes_leg = ax.legend(bbox_to_anchor=(T_BOUNCE + LEGEND_GAP, 1.0), ncol=2, **kw)
    ax.add_artist(modes_leg)
    fig.draw_without_rendering()
    y_below = ax.transAxes.inverted().transform(modes_leg.get_window_extent().p0)[1]
    pad = (modes_leg.borderpad + modes_leg.borderaxespad) * kw["fontsize"] * fig.dpi / 72 / ax.bbox.height
    y_below += pad   # cancel the second legend's own top padding so the two stack flush
    ax.legend(handles=[Line2D([0], [0], color="k", ls="-.", label="NR"),   # columns fill top-down: arrow under NR
                       constant_marker_handle(r"$|\hat{C}_{\rm const}|$"),
                       Line2D([0], [0], color="k", ls=":", label="Perturbative")],
              bbox_to_anchor=(T_BOUNCE + LEGEND_GAP, y_below), ncol=2, **kw)
    return fig


def main(variant=""):
    modes = VARIANTS[variant]
    print(f"Loading {SXS_ID}...", flush=True)
    t_nr, h22_nr, Mf, chif = load_sxs_data(SXS_ID)
    t_nr = t_nr / Mf   # remnant-mass units, as Teukode (whose background is the remnant)
    print(f"  Mf = {Mf:.6f}  chif = {chif:.6f}")

    print(f"Loading Teukode data (a={TEUK_CHIF})...", flush=True)
    t_teuk, h22_teuk = load_teukode_data(TEUK_DIR, t_shift=TEUK_T_SHIFT)

    print("Fitting NR and Teukode data...", flush=True)
    C_nr = fit_amplitudes(t_nr, h22_nr, modes, T0_ARRAY, T_FIT, lambda_reg=LAMBDA_REG,
                          Mf=1.0, chif=chif, spherical_modes=[(2, 2)])
    C_teuk = fit_amplitudes(t_teuk, h22_teuk, modes, T0_ARRAY, T_FIT, lambda_reg=LAMBDA_REG,
                            Mf=TEUK_MF, chif=TEUK_CHIF, spherical_modes=[(2, 2)])

    ref_col = modes.index((2, 2, 0, 1))
    ref_idx = np.argmin(np.abs(T0_ARRAY - NORM_T0))
    C_nr   = C_nr / C_nr[ref_idx, ref_col]
    C_teuk = C_teuk / C_teuk[ref_idx, ref_col]

    A_exc = kerr_constant_amplitudes(TEUK_MF, delta=DELTA)
    print("  excitation arrows:", {mode: float(f"{v:.3g}") for mode, v in A_exc.items()})
    late = (T0_ARRAY >= 15.0) & (T0_ARRAY <= 30.0)
    for i, mode in enumerate(modes):
        print(f"  {mode}: median |C| (t0 = 15-30M) NR {np.median(np.abs(C_nr[late, i])):.3g}, "
              f"Teukode {np.median(np.abs(C_teuk[late, i])):.3g}, const {A_exc.get(mode, np.nan):.3g}")
    save(plot_amplitudes(T0_ARRAY, C_nr, C_teuk, A_exc, modes), "07_kerr_NR" + (f"_{variant}" if variant else ""))


if __name__ == "__main__":
    import sys
    main(*sys.argv[1:2])

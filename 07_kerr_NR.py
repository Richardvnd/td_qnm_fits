"""Fitted amplitudes for NR (SXS:BBH:0305, dash-dot) and Teukode (dotted), (2,2,0,+) = 1 at NORM_T0.

Single column: prograde (top) and retrograde (bottom), n <= N_MAX. The (3,2,0,+) mode is included in the fit
(through its spheroidal-spherical mixing into the (2,2) channel) and plotted in grey in the prograde panel.

Arrows: constant amplitudes for n = 0-2 (prograde) of a Kerr quasi-circular inspiral (core.KERR_QC_AMPS, light ring
at u = -5.01251 M), referred to Teukode t = 0 through the light-ring time (core.kerr_constant_amplitudes).
Vertical lines: bounce times of Arnaudo & Withers (arXiv:2611.03791), oblate bounce for the prograde row and prolate
bounce for the retrograde row (see kerr_bounce.py), placed on the Teukode axis through the Della Rocca light-ring
time (core.KERR_LR_DELTA, shifted to this frame).
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from core import load_teukode_data, load_sxs_data, mode_set, kerr_constant_amplitudes, KERR_LR_DELTA
from kerr_bounce import bounce_minus_light_ring
from fitting import fit_amplitudes
from plotting import config, mark_constants, constant_marker_handle, save, TIME_MARKER_STYLE

# ── Configuration ──────────────────────────────────────────────────────────────
SXS_ID        = "SXS:BBH:0305"
TEUK_DIR      = "data_all"   # private Teukode waveform
TEUK_CHIF     = 0.6921
TEUK_MF       = 1.0
TEUK_T_SHIFT  = 6.5        # [M] Teukode t = 0 sits TEUK_T_SHIFT after its strain peak (6.5 best matches the NR amplitudes)
LAMBDA_REG    = 0 #1e-4
N_MAX         = 2
T0_ARRAY      = np.arange(-10.0, 39.0 + 1e-9, 0.1)
T_FIT         = 100.0
INCLUDE_RETRO = True

NORM_T0 = 10.0   # [M] normalise (2,2,0,+) amplitude to 1 at this t0

# KERR_LR_DELTA was calibrated in the TEUK_T_SHIFT = 6 frame; re-express it in this one.
EXC_FRAME_SHIFT = 6.0
DELTA = KERR_LR_DELTA - (EXC_FRAME_SHIFT - TEUK_T_SHIFT)

# Bounce times on the Teukode axis: the light ring of arXiv:2512.07959 (a = 0.68, the spin of their Fig. 2 that
# the Teukode waveform was aligned to) sits at t = -DELTA; u_B - u_LR for the same a = 0.68 ISCO plunge.
BOUNCE_SPIN = 0.68
_DU = bounce_minus_light_ring(BOUNCE_SPIN)
T_BOUNCE = {1: -DELTA + _DU["oblate"], -1: -DELTA + _DU["prolate"]}   # row sign -> t [M]

X_LIM = (T0_ARRAY[0], T0_ARRAY[-1])
LEGEND_GAP = 0.3   # [M] legends start this far right of the bounce line
Y_LIM = [(1e-2, 1e2), (1e-4, 1e2)]   # prograde, retrograde

MODE_320 = (3, 2, 0, 1)   # mixes into the (2,2) channel; fitted alongside the (2,2,n,±) overtones
MODES = mode_set(N_MAX, INCLUDE_RETRO) + [MODE_320]
COLOR_320 = "0.35"


def plot_amplitudes(t0_array, C_nr, C_teuk, A_exc, modes):
    """NR (dash-dot) vs Teukode (dotted) amplitudes, one panel per rotation sense; excitation amplitudes as arrows."""
    mode_col = {(sign, n): i for i, (ell, _, n, sign) in enumerate(modes) if ell == 2}
    idx_320 = modes.index(MODE_320)
    fig, axes = plt.subplots(2, 1, figsize=(config.fig_width, config.fig_height * 1.9), sharex=True,
                             gridspec_kw={"hspace": 0.08})
    fig.set_layout_engine("none")
    fig.subplots_adjust(left=0.17, right=0.94, top=0.98, bottom=0.09)

    for row, (ax, sign, label) in enumerate(zip(axes, (1, -1), ("Prograde", "Retrograde"))):
        for n in range(N_MAX + 1):
            idx = mode_col[(sign, n)]
            color = config.colors[n]
            ax.semilogy(t0_array, C_nr[:, idx], color=color, ls="-.", label=rf"$n={n}$")
            ax.semilogy(t0_array, C_teuk[:, idx], color=color, ls=":")
        if sign == 1:
            ax.semilogy(t0_array, C_nr[:, idx_320], color=COLOR_320, ls="-.", label=r"$(3,2,0)$")
            ax.semilogy(t0_array, C_teuk[:, idx_320], color=COLOR_320, ls=":")
            exc = list(range(min(N_MAX + 1, len(A_exc))))
            mark_constants(ax, A_exc[exc], [config.colors[n] for n in exc])
        ax.axvline(T_BOUNCE[sign], color=config.color_bounce, **TIME_MARKER_STYLE)
        ax.set_xlim(*X_LIM)
        ax.set_ylim(*Y_LIM[row])
        ax.set_ylabel(f"{label}\n" + r"$|\hat{C}|$")
    axes[-1].set_xlabel(r"$t_0$ [$M$]")
    # Legends start just right of each panel's bounce line.
    anchor = {ax: dict(bbox_to_anchor=(T_BOUNCE[sign] + LEGEND_GAP, 1.0), bbox_transform=ax.get_xaxis_transform())
              for ax, sign in zip(axes, (1, -1))}
    axes[0].add_artist(axes[0].legend(loc="upper left", **anchor[axes[0]], fontsize=7, ncol=2, handlelength=1.8, labelspacing=0.3, columnspacing=0.8))
    axes[1].legend(handles=[
        Line2D([0], [0], color="k", ls="-.", label="NR"),
        Line2D([0], [0], color="k", ls=":", label="Perturbative"),
        constant_marker_handle(r"$|\hat{C}_{22n}|$"),
    ], loc="upper left", **anchor[axes[1]], fontsize=7, handlelength=1.8, labelspacing=0.3)
    fig.align_ylabels(axes)
    return fig


def main():
    print(f"Loading {SXS_ID}...", flush=True)
    t_nr, h22_nr, Mf, chif = load_sxs_data(SXS_ID)
    print(f"  Mf = {Mf:.6f}  chif = {chif:.6f}")

    print(f"Loading Teukode data (a={TEUK_CHIF})...", flush=True)
    t_teuk, h22_teuk = load_teukode_data(TEUK_DIR, t_shift=TEUK_T_SHIFT)

    print("Fitting NR and Teukode data...", flush=True)
    C_nr = fit_amplitudes(t_nr, h22_nr, MODES, T0_ARRAY, T_FIT, lambda_reg=LAMBDA_REG,
                          Mf=Mf, chif=chif, spherical_modes=[(2, 2)])
    C_teuk = fit_amplitudes(t_teuk, h22_teuk, MODES, T0_ARRAY, T_FIT, lambda_reg=LAMBDA_REG,
                            Mf=TEUK_MF, chif=TEUK_CHIF, spherical_modes=[(2, 2)])

    ref_col = MODES.index((2, 2, 0, 1))
    ref_idx = np.argmin(np.abs(T0_ARRAY - NORM_T0))
    C_nr   = C_nr / C_nr[ref_idx, ref_col]
    C_teuk = C_teuk / C_teuk[ref_idx, ref_col]

    A_exc = kerr_constant_amplitudes(TEUK_CHIF, TEUK_MF, delta=DELTA)
    print("  excitation arrows (n=0,1,2):", np.round(A_exc, 3))
    for row, sign in enumerate((1, -1)):
        cols = [MODES.index((2, 2, n, sign)) for n in range(N_MAX + 1)]
        print(f"  sign {sign:+d}: NR range [{C_nr[:, cols].min():.1e}, {C_nr[:, cols].max():.1e}], "
              f"Teukode [{C_teuk[:, cols].min():.1e}, {C_teuk[:, cols].max():.1e}]")
    save(plot_amplitudes(T0_ARRAY, C_nr, C_teuk, A_exc, MODES), "07_kerr_NR")


if __name__ == "__main__":
    main()

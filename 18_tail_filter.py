"""How the tail is isolated and removed (quasi-circular): |Re| of the waveform h, the rational-filtered waveform F[h]
(every (2,2,n,+-) QNM with n <= 7 removed), the tail model fitted through the filter, F[tail] = F[h], the same model
unfiltered, and the filtered residual F[h - tail], i.e. what neither the QNMs nor the tail model account for.

    18_tail_filter_qp         RWZ, tail = 14 real exponentials switched on at t_S, fitted on [t_S + 2, 450] M (as in 16_)
    18_tail_filter_power_qp   RWZ, tail = sum_{p=4..8} c_p (t + 20)^-p, fitted on [60, 450] M only and extrapolated back.
                              60 M is the latest start that still extrapolates reliably: the residual at t_S stays at
                              3-5% for starts in 30-60 M, then grows (~20% at 80 M, ~55% at 100 M) because the five
                              power laws become nearly degenerate late. A prompt e^{-t/4} is down by e^{-15} at 60 M
    18_tail_filter_ca         analytical data (time-dependent amplitudes): h and F[h] only
    18_tail_filter_const_ca   the same with the constant table amplitudes (from the bounce on); F[h] of the
                              time-dependent data is drawn for comparison
    18_tail_filter_compare_qp is what the late power-law tail leaves in the RWZ data the same signal as the analytical
                              F[h] (time-dependent amplitudes)? |F[h - h_tail]| for power laws fitted from 60 M with
                              offsets t_c = 10-40 M (band; line: 20 M, as above) and from 30 M (t_c = 20 M), against
                              |F[h]| of the analytical data. Complex magnitudes, from t_S

The fit window is shaded. The models are drawn in full, including their smooth switch-on around t_S
(erf, width 2 M); the residual is drawn from t_S.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline

from cases import run
from core import analytical_waveform, mode_set, qnm_frequencies
from plotting import config, mark_times, save
from tail import fit_exp_tail, rational_filter, smooth_step

NAME        = "18_tail_filter"
OMEGAS      = qnm_frequencies(mode_set(7))
X_LIM       = (-20.0, 40.0)
Y_LIM       = (1e-11, 10.0)
Y_LIM_CONST = (1e-15, 1e2)    # F[h_const]: ~50 before the bounce, ~1e-12 after
TAPER_START = -70.0               # as in tail.fit_exp_tail
POWERS, POWER_SHIFT, POWER_T_A = range(4, 9), 20.0, 60.0
COMPARE_SHIFTS, COMPARE_X_LIM = (10.0, 20.0, 30.0, 40.0), (0.0, 40.0)
C_FILTERED, C_TAIL, C_RESIDUAL = "C0", "C3", "#7fbfe8"


def filtered(t, h):
    return rational_filter(t, h * smooth_step(t, TAPER_START, 5.0), OMEGAS)


def prepare_analytical(t, h, t_join=52.0, extend=300.0, sigma=20.0):
    """Make the analytical data filterable. Their time samples are not quite uniform (spacing varies by ~3e-6 M), and
    the FFT filter assumes they are: unresampled, that alone leaves F[h] ~ 1e-5 after t_S, even for constant-amplitude
    QNMs. So they are first spline-resampled onto a uniform grid (constant-amplitude QNMs then filter to ~1e-12). They
    stop at 57 M, and the anti-causal filter would carry that edge back to early times, so they are continued from
    ``t_join`` with an n <= 3 QNM fit to [35, 55] M (removed exactly by the filter). Finally a Gaussian low-pass
    |omega| < ~sigma removes grid-scale noise, including what a hard switch-on (the constant data at the bounce) leaves."""
    t_u = np.linspace(t[0], t[-1], len(t))
    t, h = t_u, CubicSpline(t, h.real)(t_u) + 1j * CubicSpline(t, h.imag)(t_u)
    om = qnm_frequencies(mode_set(3))
    dt = t[1] - t[0]
    t_ext = np.concatenate([t, t[-1] + dt * np.arange(1, int(extend / dt) + 1)])
    m = (t >= 35) & (t <= 55)
    c, *_ = np.linalg.lstsq(np.exp(-1j * np.outer(t[m], om)), h[m], rcond=None)
    blend = smooth_step(t_ext, t_join, 1.0)
    h_ext = (1 - blend) * np.pad(h, (0, len(t_ext) - len(t))) + blend * (np.exp(-1j * np.outer(t_ext, om)) @ c)
    w = 2 * np.pi * np.fft.fftfreq(len(t_ext), dt)
    return t_ext, np.fft.ifft(np.fft.fft(h_ext) * np.exp(-w ** 2 / (2 * sigma ** 2)))


def draw(case, t, h, name, tail=None, t_a=None, reference=None, y_lim=Y_LIM):
    show = (t >= X_LIM[0] - 1) & (t <= X_LIM[1] + 1)
    late = show & (t >= case.times["t_stable"])

    def line(x, mask=show, **kw):
        ax.semilogy(t[mask], np.abs(x[mask].real), **kw)

    fig, ax = plt.subplots(figsize=(config.fig_width_2, config.fig_height))
    if tail is None:
        line(h, color="k", lw=0.9, label=r"$h$")
        line(filtered(t, h), color=C_FILTERED, lw=0.9, label=r"$\mathcal{F}[h]$")
        if reference is not None:
            t_r, h_r = reference
            keep = (t_r >= X_LIM[0] - 1) & (t_r <= X_LIM[1] + 1)
            ax.semilogy(t_r[keep], np.abs(filtered(t_r, h_r)[keep].real), color=C_FILTERED, lw=0.9, ls="--",
                        alpha=0.6, label=r"$\mathcal{F}[h]$, time-dependent")
    else:
        ax.axvspan(t_a, X_LIM[1], color="0.94", lw=0, zorder=0)
        F_h, F_tail = filtered(t, h), rational_filter(t, tail, OMEGAS)
        line(h, color="k", lw=0.9, label=r"$h$")
        line(F_h, color=C_FILTERED, lw=0.9, label=r"$\mathcal{F}[h]$")
        line(F_tail, color=C_TAIL, lw=0.9, ls="--",
             label=r"$\mathcal{F}[h_{\rm tail}]$")
        line(tail, color=C_TAIL, lw=0.9, label=r"$h_{\rm tail}$")
        line(F_h - F_tail, late, color=C_RESIDUAL, lw=0.9, label=r"$\mathcal{F}[h - h_{\rm tail}]$")
    mark_times(ax, case.meta, peak=True, stable=True)
    ax.set_xlim(*X_LIM)
    ax.set_ylim(*y_lim)
    ax.set_xlabel(r"$t$ [$M$]")
    ax.set_ylabel(r"$|{\rm Re}\,(\cdot)|$")
    ax.legend(fontsize=7, loc="lower left", frameon=False)
    save(fig, name, case)


def power_tail(t, h, t_S, t_a, shift=POWER_SHIFT):
    basis = [np.clip(t + shift, 1.0, None) ** (-float(p)) for p in POWERS]
    return fit_exp_tail(t, h, OMEGAS, t_on=t_S, t_a=t_a, basis=basis)


def draw_comparison(case, name):
    """RWZ residual after the power-law tail against the analytical F[h] (see the module docstring)."""
    from cases import load_case
    t, h, t_S = case.t, case.h, case.times["t_stable"]
    F_h = filtered(t, h)
    resid = {shift: np.abs(F_h - rational_filter(t, power_tail(t, h, t_S, POWER_T_A, shift)[0], OMEGAS))
             for shift in COMPARE_SHIFTS}
    early = np.abs(F_h - rational_filter(t, power_tail(t, h, t_S, 30.0)[0], OMEGAS))
    ca = load_case("ca")
    t_a, h_a = prepare_analytical(ca.t, ca.h)
    F_a = np.abs(filtered(t_a, h_a))

    fig, ax = plt.subplots(figsize=(config.fig_width_2, config.fig_height))
    on = (t >= t_S) & (t <= COMPARE_X_LIM[1] + 1)
    on_a = (t_a >= t_S) & (t_a <= COMPARE_X_LIM[1] + 1)
    lo, hi = np.min([r[on] for r in resid.values()], axis=0), np.max([r[on] for r in resid.values()], axis=0)
    ax.fill_between(t[on], lo, hi, color=C_RESIDUAL, alpha=0.35, lw=0,
                    label=rf"RWZ $|\mathcal{{F}}[h - h_{{\rm tail}}]|$, fit $\geq {POWER_T_A:g}M$, $t_c = {COMPARE_SHIFTS[0]:g}$-${COMPARE_SHIFTS[-1]:g}M$")
    ax.semilogy(t[on], resid[POWER_SHIFT][on], color=C_RESIDUAL, lw=1.0,
                label=rf"same, $t_c = {POWER_SHIFT:g}M$")
    ax.semilogy(t[on], early[on], color=C_RESIDUAL, lw=1.0, ls="--",
                label=rf"same, fit $\geq 30M$, $t_c = {POWER_SHIFT:g}M$")
    ax.semilogy(t[on], np.abs(F_h)[on], color="0.6", lw=0.9, label=r"RWZ $|\mathcal{F}[h]|$ (tail kept)")
    dt_a = t_a[1] - t_a[0]   # a further low-pass |omega| < ~2 for readability (the raw curve is drawn faint)
    w = 2 * np.pi * np.fft.fftfreq(len(t_a), dt_a)
    F_a_smooth = np.abs(np.fft.ifft(np.fft.fft(filtered(t_a, h_a)) * np.exp(-w ** 2 / (2 * 2.0 ** 2))))
    ax.semilogy(t_a[on_a], F_a[on_a], color=C_FILTERED, lw=0.5, alpha=0.3)
    ax.semilogy(t_a[on_a], F_a_smooth[on_a], color=C_FILTERED, lw=1.1,
                label=r"analytical $|\mathcal{F}[h]|$ (smoothed; raw faint)")
    mark_times(ax, case.meta, peak=True, stable=True)
    ax.set_xlim(*COMPARE_X_LIM)
    ax.set_ylim(1e-12, 1e-3)
    ax.set_xlabel(r"$t$ [$M$]")
    ax.set_ylabel(r"$|\cdot|$")
    ax.legend(fontsize=6.5, loc="lower left", frameon=False)
    save(fig, name, case)


def main(case, recompute):
    if not case.perturbative:
        td = prepare_analytical(case.t, case.h)
        draw(case, *td, NAME)
        t_c, h_c = analytical_waveform(case.meta, case.amp, amplitudes="constant")
        draw(case, *prepare_analytical(t_c, np.nan_to_num(h_c)), f"{NAME}_const", reference=td, y_lim=Y_LIM_CONST)
        return
    t, h, t_S = case.t, case.h, case.times["t_stable"]
    power_laws = [np.clip(t + POWER_SHIFT, 1.0, None) ** (-float(p)) for p in POWERS]
    for name, t_a, basis in ((NAME, t_S + 2.0, None), (f"{NAME}_power", POWER_T_A, power_laws)):
        tail, rms = fit_exp_tail(t, h, OMEGAS, t_on=t_S, t_a=t_a, basis=basis)
        print(f"  {name}: relative rms through the filter = {rms:.1e}, |tail(t_S)| = {abs(np.interp(t_S, t, tail)):.1e}")
        draw(case, t, h, name, tail, t_a)
    draw_comparison(case, f"{NAME}_compare")


if __name__ == "__main__":
    run(main, __doc__, variants=("ca", "qp"))

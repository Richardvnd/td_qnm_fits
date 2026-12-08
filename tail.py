"""Late-time tail of the RWZ waveform from the rational QNM filter (Ma et al., arXiv:2207.10870): power-law (fit_tail)
or branch-cut exponential (fit_exp_tail) model.

The filter prod_n (w - w_n)/(w - w_n*) removes every listed QNM exactly. It is anti-causal, so the filtered data at
t depend only on the data at t' >= t: once the amplitudes are constant (t > t_S) what is left is the filtered tail.
The filter also distorts the tail (to first order a ~30 M time advance), so the tail is found by fitting a model
through the filter, F[model] = F[h], and the unfiltered model is subtracted.
"""

import numpy as np
from scipy.special import erf

GLITCH = (190.0, 240.0)   # [M, peak frame] numerical spike in the ID00 RWZ data near t = 205 M, excluded by default


def smooth_step(t, t_on, width=2.0):
    """C-infinity switch from 0 to 1 around ``t_on`` (a hard edge aliases into later times through the filter)."""
    return 0.5 * (1 + erf((t - t_on) / width))


def rational_filter(t, h, omegas, pad=4000.0):
    """Apply prod (w - w_n)/(w - w_n*) to h ~ e^{-i w t} on a uniform grid, zero-padded by ``pad`` [M] each side."""
    dt = t[1] - t[0]
    n_pad = int(pad / dt)
    x = np.concatenate([np.zeros(n_pad), h, np.zeros(n_pad)])
    w = -2 * np.pi * np.fft.fftfreq(len(x), dt)   # numpy's e^{-2 pi i f t} kernel -> w = -2 pi f
    F = np.ones(len(x), complex)
    for wn in omegas:
        F *= (w - wn) / (w - np.conj(wn))
    return np.fft.ifft(np.fft.fft(x) * F)[n_pad:n_pad + len(h)]


def fit_tail(t, h, omegas, tau=20.0, powers=(4, 5, 6, 7, 8), t_a=15.0, t_b=450.0, taper_start=-70.0,
             taper_end=None, glitch=GLITCH):
    """Tail model sum_k c_k (t + tau)^-p_k fitted through the filter on [t_a, t_b] with relative weights.

    p = 0 gives a constant offset. ``taper_end`` smoothly switches the data off there (for data that stop before
    they have decayed; the model is tapered identically); ``glitch`` is an excluded (start, end) interval, or None.
    Returns (tail(t), relative rms of the filtered fit). The model is switched on smoothly at ``t_a``: earlier than
    that it is an unconstrained extrapolation.
    """
    end = 1.0 if taper_end is None else 1 - smooth_step(t, taper_end, 3.0)
    y = rational_filter(t, h * smooth_step(t, taper_start, 5.0) * end, omegas)
    on = smooth_step(t, t_a - 15.0)
    basis = np.array([on * np.clip(t + tau, 1e-3, None) ** (-p) for p in powers])
    filtered_basis = np.array([rational_filter(t, b * end, omegas) for b in basis])

    m = (t >= t_a) & (t <= t_b)
    if glitch is not None:
        m &= ~((t > glitch[0]) & (t < glitch[1]))
    w = 1 / np.abs(y[m])
    M = (filtered_basis[:, m] * w).T
    c, *_ = np.linalg.lstsq(M, y[m] * w, rcond=None)
    rms = np.sqrt(np.mean(np.abs(M @ c - y[m] * w) ** 2))
    return (c @ basis) * smooth_step(t, t_a), rms


def despike(t, h, spans):
    """Linear interpolation (real and imaginary parts) across each (start, end) interval in ``spans``."""
    h = h.copy()
    for a, b in spans:
        m = (t > a) & (t < b)
        h[m] = np.interp(t[m], t[~m], h.real[~m]) + 1j * np.interp(t[m], t[~m], h.imag[~m])
    return h


def fit_exp_tail(t, h, omegas, rates=np.geomspace(1e-3, 1.0, 14), t_on=5.66, t_b=450.0, glitch=GLITCH,
                 taper_start=-70.0, envelope=None, basis=None, t_a=None):
    """Non-QNM part of h as a discretised branch cut, sum_k c_k e^{-s_k t} (real decay rates ``rates``), fitted
    through the rational filter on [t_on + 2, t_b] and switched on smoothly at ``t_on``.

    Unlike the power laws of fit_tail this basis stays finite at early times, so it can be switched on at t_S; the
    basis is very ill-conditioned (only the summed tail is meaningful, not the c_k). Needs data that run well past
    t_b (no end taper). ``glitch``: one (start, end) interval or a list of them, excluded from the fit.
    Weights: relative, 1/|F[h]|, or with ``envelope`` [M] 1/(running maximum of |F[h]| over that window), which
    stays finite where the filtered data cross zero (e.g. the news). ``basis``: functions sampled on t that replace the
    exponentials (e.g. power laws); ``t_a``: start of the fit, default t_on + 2. Returns (tail(t), relative rms of the fit).
    """
    from scipy.ndimage import maximum_filter1d
    y = rational_filter(t, h * smooth_step(t, taper_start, 5.0), omegas)
    on = smooth_step(t, t_on, 2.0)
    if basis is None:
        basis = [np.exp(-s * np.clip(t, -50.0, None)) for s in rates]
    basis = on * np.array(basis)
    filtered_basis = np.array([rational_filter(t, b, omegas) for b in basis])
    m = (t >= (t_on + 2.0 if t_a is None else t_a)) & (t <= t_b)
    for a, b in ([] if glitch is None else [glitch] if np.ndim(glitch) == 1 else glitch):
        m &= ~((t > a) & (t < b))
    scale = np.abs(y) if envelope is None else maximum_filter1d(np.abs(y), size=int(envelope / (t[1] - t[0])) | 1)
    w = 1 / scale[m]
    M = (filtered_basis[:, m] * w).T
    c, *_ = np.linalg.lstsq(M, y[m] * w, rcond=None)
    return c @ basis, np.sqrt(np.mean(np.abs(M @ c - y[m] * w) ** 2))

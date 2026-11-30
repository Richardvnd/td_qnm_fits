"""Least-squares ringdown fits: sum_j C_j e^{-i w_j (t - t0)} over the window [t0, t0 + T).

``data`` is one channel (array) or {(l, m): array}. Spheroidal-spherical mode mixing is used when ``data`` is a dict
or ``spherical_modes`` is given (Kerr fits); otherwise each mode enters its channel with unit weight.
"""

import numpy as np
import qnm

from core import mismatch, qnm_frequencies


def _mu(ell, m, ellp, mp, nprime, sign, chif, s=-2):
    """Mixing of spheroidal QNM (ellp, mp, nprime, sign) into spherical (ell, m)."""
    if mp != m:
        return 0.0j
    mu = qnm.modes_cache(s=s, l=ellp, m=mp * sign, n=nprime)(a=chif)[2][ell - max(abs(m), abs(s))]
    return (-1) ** (ell + ellp) * np.conj(mu) if sign == -1 else mu


def mixing_coefficients(spherical_modes, modes, chif):
    """mu[i][j]: mixing of spheroidal mode j into spherical channel i."""
    return [[_mu(*lm, *mode, chif) for mode in modes] for lm in spherical_modes]


def fit(times, data, modes, t0, T=100.0, Mf=1.0, chif=0.0, lambda_reg=0.0, frequencies=None,
        spherical_modes=None, mu=None):
    """Least-squares (ridge if ``lambda_reg`` > 0) fit at one ``t0``.

    ``frequencies`` overrides the QNM frequencies of ``modes`` (it may append extra, non-QNM terms when there is no
    mixing). Returns {'C', 'model', 'mismatch', 'times'}; C is referred to t0.
    """
    if frequencies is None:
        frequencies = qnm_frequencies(modes, chif, Mf)
    window = (times >= t0) & (times < t0 + T)
    tw = times[window]
    phases = np.exp(-1j * np.outer(tw - t0, frequencies))

    if isinstance(data, dict) or spherical_modes is not None:
        if not isinstance(data, dict):
            data = {spherical_modes[0]: data}
        spherical_modes = spherical_modes or list(data)
        mu = mixing_coefficients(spherical_modes, modes, chif) if mu is None else mu
        a = np.concatenate([phases * np.asarray(m) for m in mu])
        d = np.concatenate([data[lm][window] for lm in spherical_modes])
    else:
        a, d = phases, data[window]

    if lambda_reg > 0:
        C = np.linalg.solve(a.conj().T @ a + lambda_reg * np.eye(a.shape[1]), a.conj().T @ d)
    else:
        C = np.linalg.lstsq(a, d, rcond=None)[0]
    model = a @ C
    n = len(tw)
    channels = len(d) // n
    return {"C": C, "model": model, "times": tw,
            "mismatch": mismatch(tw, [model[i * n:(i + 1) * n] for i in range(channels)],
                                 [d[i * n:(i + 1) * n] for i in range(channels)])}


def fit_amplitudes(times, data, modes, t0_array, T, lambda_reg=0.0, Mf=1.0, chif=0.0, spherical_modes=None,
                   frequencies=None, decay_correct=True):
    """|C| at every t0, shape (len(t0_array), n_terms): decay-corrected (referred to t = 0, comparable to
    core.get_analytical_amplitude) by default, or as fitted (referred to t0)."""
    if frequencies is None:
        frequencies = qnm_frequencies(modes, chif, Mf)
    mixing = isinstance(data, dict) or spherical_modes is not None
    mu = None
    if mixing:
        spherical_modes = spherical_modes or list(data)
        mu = mixing_coefficients(spherical_modes, modes, chif)
    C = np.array([fit(times, data, modes, t0, T, Mf, chif, lambda_reg, frequencies, spherical_modes, mu)["C"]
                  for t0 in t0_array])
    if decay_correct:
        C = C * np.exp(1j * np.outer(t0_array, frequencies))
    return np.abs(C)


def ls_mismatch_sweep(times, data, t0_array, modes, T, Mf=1.0, chif=0.0, lambda_reg=0.0):
    """Mismatch of the least-squares fit over [t0, t0 + T) for each t0."""
    frequencies = qnm_frequencies(modes, chif, Mf)
    return np.array([fit(times, data, modes, t0, T, Mf, chif, lambda_reg, frequencies)["mismatch"]
                     for t0 in t0_array])

"""Data loading, the analytical QNM model and shared numerics for td_qnm_fits.

Conventions: peak frame (t = 0 at the RWZ strain peak); amplitude arrays have shape (2, n+1, ...), axis 0 index 0 =
co-rotating, 1 = counter-rotating; modes are (l, m, n, sign) tuples, sign -1 giving the mirror mode -conj(omega).
"""

import json
import os
import re

import numpy as np
import qnm
from scipy.integrate import quad
from scipy.signal import savgol_filter

# Late-time cutoff [M, peak frame] of the analytical amplitudes, below every package's frozen tail
# (ID00 58.7M, ID10 59.5M). RWZ data are not cut here.
T_END_SAFE = 57.0

_trapezoid = getattr(np, "trapezoid", None) or np.trapz   # numpy < 2.0

# Public inputs (in the repository) and private raw waveforms (RWZ, Teukode; gitignored, on request).
PUBLIC_DATA  = "data_public"
PRIVATE_DATA = "data_all"
PACKAGE_ROOT = f"{PUBLIC_DATA}/QNM_amplitude_packages"
RESOLUTION_ROOT = "QNM_amplitude_packages_v2"   # packages at integration resolutions N_int = 10k/20k/40k
RESOLUTIONS = (10, 20, 40)


def _private_path(path):
    """Mirror of a ``PUBLIC_DATA`` path under ``PRIVATE_DATA``."""
    return os.path.join(PRIVATE_DATA, os.path.relpath(path, PUBLIC_DATA))


def _resolve_package_dir(package_dir, resolution=20):
    """Package path at resolution N_int (thousands); 20 is the default package. Falls back to the private mirror."""
    if resolution not in RESOLUTIONS:
        raise ValueError(f"resolution must be one of {RESOLUTIONS}, got {resolution!r}")
    if resolution == 20:
        return package_dir
    base = re.sub(r"_Nint\d+$", "", os.path.basename(str(package_dir).rstrip("/")))
    path = os.path.join(PUBLIC_DATA, RESOLUTION_ROOT, f"{base}_Nint{resolution * 1000}")
    return path if os.path.isdir(path) else _private_path(path)


def package_path(dataset):
    """Path of the amplitude package for ``dataset`` ('ID00' quasi-circular, 'ID10' radial infall)."""
    return f"{PACKAGE_ROOT}/qnm_l2_m2_{dataset}_N7"


def mode_set(n_max, include_retro=True, ell=2, m=2):
    """[(l, m, n, sign)]: co-rotating n = 0..n_max, then optionally counter-rotating."""
    return [(ell, m, n, sign) for sign in ((1, -1) if include_retro else (1,)) for n in range(n_max + 1)]


def qnm_frequencies(modes, chif=0.0, Mf=1.0, s=-2):
    """Complex frequencies of (l, m, n, sign) modes."""
    out = []
    for l, m, n, sign in modes:
        omega = qnm.modes_cache(s=s, l=l, m=m * sign, n=n)(a=chif)[0] / Mf
        out.append(-np.conj(omega) if sign == -1 else omega)
    return np.array(out)


def _branch_frequencies(n_max, sign, ell=2, m=2):
    return qnm_frequencies([(ell, m, n, sign) for n in range(n_max + 1)])


def mismatch(times, wf1, wf2):
    """Mismatch (qnmfits definition); lists of waveforms are summed over channels."""
    wf1, wf2 = (list(w) if isinstance(w, (list, tuple)) else [w] for w in (wf1, wf2))
    inner = lambda a, b: sum(np.real(_trapezoid(x * np.conj(y), x=times)) for x, y in zip(a, b))
    return 1.0 - inner(wf1, wf2) / np.sqrt(inner(wf1, wf1) * inner(wf2, wf2))


# ── Analytical amplitude packages ─────────────────────────────────────────────

def load_package(package_dir, data_type="strain", resolution=20):
    """(meta, amplitude arrays) of a package; ``data_type='psi4'`` converts the amplitudes."""
    package_dir = _resolve_package_dir(package_dir, resolution)
    with open(f"{package_dir}/metadata.json") as f:
        meta = json.load(f)
    data = dict(np.load(f"{package_dir}/amplitudes.npz"))
    if data_type == "psi4":
        data["A_22npm"] = convert_analytical_to_psi4(data["A_22npm"], data["tau_minus_rho_plus"])
    return meta, data


def _t_peak(meta):
    return meta["coefficient_provenance"]["rwz_h22_peak_tau"]


R_BOUNCE = 2.5569   # [M] bounce radius, tortoise x(r) = 0


def plunge_energy_momentum(meta):
    """(E, L): radial infall from rest, or the ISCO geodesic plunge (the radiation-reacted quasi-circular run has
    E = 0.94220, L = 3.45697 at r_B, which moves t_stable by only -0.006 M)."""
    if meta["coefficient_provenance"]["eccentricity"] == 1.0:
        return 1.0, 0.0
    return np.sqrt(8 / 9), 2 * np.sqrt(3)


def stable_minus_bounce(E, L, r_bounce=R_BOUNCE):
    """u_S - u_B (Kuntz, arXiv:2611.05472, Eq. 12): delay after the bounce until constant amplitudes converge."""
    R = lambda r: E**2 - (1 - 2 / r) * (1 + L**2 / r**2)
    return quad(lambda r: (1 + L**2 / r**2) / (np.sqrt(R(r)) * (E + np.sqrt(R(r)))), 0, r_bounce, limit=200)[0]


def peak_frame_times(meta):
    """Key times in the peak frame: t_start, t_end, t_peak (= 0), t_lr, t_bounce, t_stable (Kuntz's u_S)."""
    std = meta["stored_time_domain"]
    t_bounce = std["tau_bounce"] - _t_peak(meta)
    return {
        "t_start":  std["tau_stored_start"] - _t_peak(meta),
        "t_end":    std["tau_stored_end"] - _t_peak(meta),
        "t_peak":   0.0,
        "t_lr":     std["tau_light_ring"] - _t_peak(meta),
        "t_bounce": t_bounce,
        "t_stable": t_bounce + stable_minus_bounce(*plunge_energy_momentum(meta)),
    }


def get_analytical_amplitude(data, meta, n_max=0):
    """Analytical amplitudes (t, A) in the peak frame, phased to match fitting.normalize_amplitudes."""
    t = data["tau"] - _t_peak(meta)
    A = data["A_22npm"][:, :n_max + 1].copy()
    for p, sign in enumerate((1, -1)):
        A[p] *= np.exp(-1j * _branch_frequencies(n_max, sign) * (_t_peak(meta) - meta["phase_time_shift"]))[:, None]
    mask = t <= T_END_SAFE
    return t[mask], A[:, :, mask]


def get_analytical_h22np(data, meta, n_max=None):
    """Per-mode analytical waveforms (t, h_modes), shape (2, n_max + 1, N), in the peak frame."""
    n_max = meta["n_max"] if n_max is None else n_max
    t = data["tau"] - _t_peak(meta)
    h = np.array([data["A_22npm"][p, :n_max + 1]
                  * np.exp(-1j * _branch_frequencies(n_max, sign)[:, None] * data["tau_minus_rho_plus"])
                  for p, sign in enumerate((1, -1))])
    mask = t <= T_END_SAFE
    return t[mask], h[:, :, mask]


def analytical_waveform(meta, data, amplitudes="time_dependent"):
    """Analytical h22 (t, h) with the package's time-dependent amplitudes, or the table's 'constant' or 'redshift'
    amplitudes (from the bounce on)."""
    if amplitudes == "time_dependent":
        t, h = get_analytical_h22np(data, meta)
        return t, h.sum(axis=(0, 1))
    t, A = constant_amplitude_series(meta, data, meta["n_max"], amplitudes)
    h = sum((A[p] * np.exp(-1j * _branch_frequencies(meta["n_max"], sign)[:, None] * t)).sum(axis=0)
            for p, sign in enumerate((1, -1)))
    return t, h


# ── Late-time constant-amplitude tables ───────────────────────────────────────

_MODE_LABEL_RE = re.compile(r"^(\d)(-?\d)(\d+)$")   # "220" = (2, 2, 0), "2-20" = (2, -2, 0)
_TABLE_COLUMNS = {"constant": "Aqnm", "redshift": "Red0"}


def constant_table_path(meta):
    """Late-time table for ``meta``'s package (ID10 has Aqnm only, n <= 6)."""
    return f"{PUBLIC_DATA}/table_l2m2_late_times_r2.5569_ID{meta['id']}.dat"


def load_constant_amplitudes(meta, n_max, kind="constant", data_type="strain"):
    """Table amplitudes on the peak-frame axes, shape (2, n_max + 1); NaN where absent.

    A_hat(t) = sqrt(24) [Aqnm e^{-i om t_peak} + Red0 e^{-t_peak/4} e^{t(i om - 1/4)}]; 'redshift' returns the
    Red0 coefficient of e^{t(i om - 1/4)}. ``data_type='psi4'`` gives -omega^2 A (constant amplitudes only).
    """
    path = constant_table_path(meta)
    with open(path) as f:
        n_cols = len(f.readline().split())
    table = np.atleast_1d(np.genfromtxt(path, names=True, encoding=None, dtype=["U8"] + ["f8"] * (n_cols - 1)))
    column = _TABLE_COLUMNS[kind]
    if f"Real_{column}" not in table.dtype.names:
        raise ValueError(f"{path} has no '{column}' column")

    A = np.full((2, n_max + 1), np.nan, dtype=complex)
    for row in table:
        _, m, n = (int(g) for g in _MODE_LABEL_RE.match(str(row["Mode"])).groups())
        if n <= n_max:
            A[0 if m > 0 else 1, n] = complex(row[f"Real_{column}"], row[f"Imaginary_{column}"])

    t_peak, sqrt24 = _t_peak(meta), meta["strain_conversion_factor"]
    for p, sign in enumerate((1, -1)):
        omegas = _branch_frequencies(n_max, sign)
        A[p] *= sqrt24 * (np.exp(-t_peak / 4) if kind == "redshift" else np.exp(-1j * omegas * t_peak))
        if data_type == "psi4":
            if kind != "constant":
                raise ValueError("psi4 table amplitudes are only defined for kind='constant'")
            A[p] *= -omegas ** 2
    return A


def constant_amplitude_series(meta, data, n_max, kind="constant"):
    """(t, A(t)) of the table amplitudes on the package grid, NaN before the bounce (0 for overtones the table
    lacks); 'redshift' includes its e^{t(i om - 1/4)} factor."""
    t = data["tau"] - _t_peak(meta)
    t = t[t <= T_END_SAFE]
    # Overtones absent from the table contribute nothing; everything is NaN before the bounce.
    A = (np.nan_to_num(load_constant_amplitudes(meta, n_max, kind))[:, :, None]
         * np.where(t >= peak_frame_times(meta)["t_bounce"], 1.0, np.nan))
    if kind == "redshift":
        for p, sign in enumerate((1, -1)):
            A[p] = A[p] * np.exp(t * (1j * _branch_frequencies(n_max, sign)[:, None] - 0.25))
    return t, A


# ── Numerical waveforms ───────────────────────────────────────────────────────

def load_rwz(package_dir, data_type="strain", meta=None, t_end=None):
    """Numerical RWZ waveform (t, h22) from the private mirror of ``package_dir``; peak frame and cut to
    t >= the package start if ``meta`` is given. The data run to ~500 M; ``t_end`` cuts them."""
    raw = np.loadtxt(f"{_private_path(package_dir)}/rwz_reference.dat", skiprows=1)
    t, h = raw[:, 0], raw[:, 4] + 1j * raw[:, 5]
    if data_type == "psi4":
        h = second_time_derivative(h, t)
    if meta is not None:
        t = t - _t_peak(meta)
        keep = t >= peak_frame_times(meta)["t_start"]
        t, h = t[keep], h[keep]
    if t_end is not None:
        keep = t <= t_end
        t, h = t[keep], h[keep]
    return t, h


def load_teukode_data(package_dir=PRIVATE_DATA, t_shift=0.0):
    """Teukode (Kerr, a = 0.6921) waveform (t, h22), t = 0 at the strain peak minus ``t_shift``.

    The early transient (first 50 M) is skipped when locating the peak.
    """
    raw = np.loadtxt(f"{package_dir}/h_teukHH10_a0.6921_r04.200_nu1.000e-03_l2_m2_hres.dat", delimiter=",")
    t, h = raw[:, 0], raw[:, 1] + 1j * raw[:, 2]
    i0 = np.argmin(np.abs(t - (t[0] + 50.0)))
    return t - t[i0 + np.argmax(np.abs(h[i0:]))] - t_shift, h


def load_sxs_data(sxs_id, data_type="strain", l=2, m=2, download=False):
    """SXS (l, m) mode with t = 0 at its strain peak: (t, h, Mf, chif). psi4 = d^2h/dt^2 (as for RWZ)."""
    import sxs

    sim = sxs.load(sxs_id, download=download)
    h = sim.strain.data[:, sim.strain.index(l, m)]
    t = sim.strain.t - sim.strain.t[np.argmax(np.abs(h))]
    if data_type == "psi4":
        h = second_time_derivative(h, t)
    spin = np.linalg.norm(sim.metadata["remnant_dimensionless_spin"])
    return t, h, float(sim.metadata["remnant_mass"]), float(spin)


def second_time_derivative(h, t):
    """d^2h/dt^2 by repeated np.gradient (strain to psi4)."""
    return np.gradient(np.gradient(h, t, edge_order=2), t, edge_order=2)


def _savgol_derivative(y, x, deriv, window_length=501, polyorder=3):
    """Savitzky-Golay derivative of complex, uniformly sampled data."""
    window_length = min(window_length, len(x) - (1 - len(x) % 2))
    window_length -= 1 - window_length % 2
    delta = float(np.median(np.diff(x)))
    kw = dict(window_length=window_length, polyorder=polyorder, deriv=deriv, delta=delta, mode="interp")
    return savgol_filter(y.real, **kw) + 1j * savgol_filter(y.imag, **kw)


def convert_analytical_to_psi4(A, tau):
    """Strain amplitudes to psi4: A'' - 2i om A' - om^2 A, (2, n+1, N) layout."""
    out = A.copy()
    for p, sign in enumerate((1, -1)):
        for n, omega in enumerate(_branch_frequencies(A.shape[1] - 1, sign)):
            a = A[p, n]
            out[p, n] = _savgol_derivative(a, tau, 2) - 2j * omega * _savgol_derivative(a, tau, 1) - omega**2 * a
    return out


# ── Mismatch of fixed-amplitude models ────────────────────────────────────────

def _model_mismatch_sweep(t, data, model, t0_array, T):
    """Mismatch of a fixed model against ``data`` over each window [t0, t0 + T)."""
    out = np.empty(len(t0_array))
    for i, t0 in enumerate(t0_array):
        w = (t >= t0) & (t < t0 + T)
        out[i] = mismatch(t[w], model[w], data[w])
    return out


def table_constant_mismatch_sweep(t, data, t0_array, A_const, modes, T):
    """Mismatch vs t0 of sum_n A_const,n e^{-i w_n t} (peak frame, fixed amplitudes)."""
    model = sum(A_const[0 if sign == 1 else 1, n] * np.exp(-1j * omega * t)
                for (_, _, n, sign), omega in zip(modes, qnm_frequencies(modes)))
    return _model_mismatch_sweep(t, data, model, t0_array, T)


def analytical_dynamical_mismatch_sweep(t, data, t0_array, amp_data, meta, modes, T):
    """Mismatch vs t0 of the analytical model restricted to ``modes``, with its true time-dependent amplitudes.

    ``t`` must lie within the analytical range (t <= T_END_SAFE).
    """
    if t[-1] > T_END_SAFE:
        raise ValueError(f"data run to t={t[-1]:.1f}M, past the analytical range T_END_SAFE={T_END_SAFE}M")
    t_ana, h_modes = get_analytical_h22np(amp_data, meta, n_max=max(n for (_, _, n, _) in modes))
    h_ana = sum(h_modes[0 if sign == 1 else 1, n] for (_, _, n, sign) in modes)
    model = np.interp(t, t_ana, h_ana.real) + 1j * np.interp(t, t_ana, h_ana.imag)
    return _model_mismatch_sweep(t, data, model, t0_array, T)


# ── Kerr comparison (Fig. 7): constant amplitudes of a quasi-circular inspiral ─

# C_lmn at u = 0 (a = 0.692; private table converted from kerr_const_amps.txt): (2,2,0-2), (3-5,2,0) and the
# counter-rotating (2,-2,0-2), with the light ring at u = KERR_QC_U_LR. KERR_LR_DELTA places that light ring at
# Teukode t = -KERR_LR_DELTA (in the t_shift = 6 frame), from matching the Teukode h22 to the full waveform of
# Della Rocca et al. (arXiv:2512.07959).
KERR_QC_AMPS  = f"{PRIVATE_DATA}/kerr_const_amps.csv"
KERR_QC_U_LR  = -5.01251
KERR_LR_DELTA = -7.58


def kerr_constant_amplitudes(Mf=1.0, delta=KERR_LR_DELTA, path=KERR_QC_AMPS):
    """{(l, m, n, sign): decay-corrected |C| / |C_220+|} at Teukode t = 0.

    h = sum C e^{-i w u} with u = t + U_LR + delta, so each amplitude at t = 0 is |C| e^{Im(w)(U_LR + delta)}.
    Table rows with m < 0 are counter-rotating modes of the |m| harmonic: by equatorial symmetry they enter it with
    amplitude C* and frequency -w*, so they are keyed (l, |m|, n, -1) with |C| and Im w unchanged.
    """
    d = np.genfromtxt(path, delimiter=",", names=True, comments=None,
                      skip_header=sum(1 for line in open(path) if line.startswith("#")))
    log_amp = {(int(r["l"]), abs(int(r["m"])), int(r["n"]), 1 if r["m"] > 0 else -1):
               np.log(np.hypot(r["C_re"], r["C_im"])) + r["omega_im"] / Mf * (KERR_QC_U_LR + delta) for r in d}
    ref = log_amp[(2, 2, 0, 1)]
    return {mode: np.exp(v - ref) for mode, v in log_amp.items()}

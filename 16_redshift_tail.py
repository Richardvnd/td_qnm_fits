"""Quasi-circular inspiral (radial infall: 17_). Low-overtone (n <= 2) fits with and without a correction for the
non-QNM content of each data set, T = 100 M, no ridge (single column, same layout as 05_).

Analytical data (ca): fits with an extra term A e^{-kappa t}, kappa = 1/(4M) (the residual of the redshift terms, which
cancel in the summed waveform), against the same fits without it (50% alpha).
RWZ data (qp): no extra term; fits to RWZ minus its tail ("No tail") against the raw RWZ ("Tail", 50% alpha). The
tail is a discretised branch cut, 14 real decaying exponentials (rates 1e-3 to 1), switched on at t_S, fitted through
the rational QNM filter and subtracted unfiltered (tail.fit_exp_tail, as for radial infall in 17_).
"""

import numpy as np

from cases import cached, run
from core import mode_set, qnm_frequencies
from fitting import fit_amplitudes
from plotting import comparison_column, save
from tail import fit_exp_tail

NAME         = "16_redshift_tail"
N_MAX        = 2
T0_ARRAY     = np.arange(-10.0, 39.0 + 1e-9, 0.05)
T_FIT        = 100.0
KAPPA        = 0.25                # horizon surface gravity 1/(4M): the redshift decay rate
MODES        = mode_set(N_MAX)
FILTER_MODES = mode_set(7)         # every (2,2,n,+-) overtone is removed when isolating the tail
Y_LIMS       = ((1e-1, 1e3), (1e-2, 1e3))   # co-, counter-rotating


def as_dict(C):
    return {(n, s): C[:, i] for i, (_, _, n, s) in enumerate(MODES)}


def corrected_fit(case):
    if case.perturbative:
        tail, rms = fit_exp_tail(case.t, case.h, qnm_frequencies(FILTER_MODES), t_on=case.times["t_stable"])
        print(f"  tail fit: relative rms through the filter = {rms:.1e}")
        return fit_amplitudes(case.t, case.h - tail, MODES, T0_ARRAY, T_FIT)
    freqs = np.append(qnm_frequencies(MODES), -1j * KAPPA)
    return fit_amplitudes(case.t, case.h, MODES, T0_ARRAY, T_FIT, frequencies=freqs)[:, :-1]


def main(case, recompute):
    settings = (N_MAX, T_FIT, T0_ARRAY.tolist())
    C_corr = cached(f"{NAME}_corr_{case.key}", settings + (("exp", 14, "tS") if case.perturbative else (KAPPA,)),
                    lambda: corrected_fit(case), recompute)
    C_raw = cached(f"{NAME}_raw_{case.key}", settings,
                   lambda: fit_amplitudes(case.t, case.h, MODES, T0_ARRAY, T_FIT), recompute)
    labels = (("No tail", "Tail") if case.perturbative else
              (r"with $\mathcal{A}e^{-\kappa t}$", r"without $\mathcal{A}e^{-\kappa t}$"))
    save(comparison_column(case, N_MAX, T0_ARRAY, as_dict(C_corr), as_dict(C_raw), *labels, Y_LIMS), NAME, case)


if __name__ == "__main__":
    run(main, __doc__, variants=("ca", "qp"))

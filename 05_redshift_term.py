"""Least-squares amplitudes with one extra redshift term R e^{-t/4M} in the fit, no ridge (single column).

After the bounce each analytical amplitude is A_n(t) = C_n + Red_n e^{(i w_n - 1/4) t}, so in the waveform the
redshift pieces collapse to a single non-oscillating term (sum_n Red_n) e^{-t/4}. They nearly cancel
(|sum Red| ~ 0.2 vs |Red_n| up to ~8); the extra term soaks up what is left.
"""

import numpy as np

from cases import cached, run
from core import mode_set, qnm_frequencies
from fitting import fit_amplitudes
from plotting import low_overtone_column, save

NAME     = "05_redshift_term"
N_MAX    = 3
T0_ARRAY = np.arange(-10.0, 39.0 + 1e-9, 0.05)
T_FIT    = 100.0
KAPPA    = 0.25          # horizon surface gravity 1/(4M): the redshift decay rate
MODES    = mode_set(N_MAX)


def plot(case, C, decay_corrected=True):
    fits = {(n, sign): C[:, i] for i, (_, _, n, sign) in enumerate(MODES)}
    return low_overtone_column(case, N_MAX, T0_ARRAY, fits,
                               **({} if decay_corrected else dict(y_lim=None, decay_corrected=False)))


def main(case, recompute):
    freqs = np.append(qnm_frequencies(MODES), -1j * KAPPA)
    C = cached(f"{NAME}_{case.key}", (N_MAX, KAPPA, T_FIT, T0_ARRAY.tolist()),
               lambda: fit_amplitudes(case.t, case.h, MODES, T0_ARRAY, T_FIT, frequencies=freqs), recompute)
    if not case.radial:   # the radial table has no redshift column
        R_sum = abs(np.nansum(case.constants(case.meta["n_max"], "redshift")))
        for t0 in (10, 15, 20, 25):
            print(f"  t0={t0}: fitted |R| = {C[np.argmin(abs(T0_ARRAY - t0)), -1]:.3f} (table |sum Red| = {R_sum:.3f})")
    save(plot(case, C[:, :-1]), NAME, case)
    save(plot(case, C[:, :-1], decay_corrected=False), f"{NAME}_nodecay", case)


if __name__ == "__main__":
    run(main, __doc__)

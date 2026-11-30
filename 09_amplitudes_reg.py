"""Least-squares amplitude sweep for a range of ridge strengths lambda^2, one overtone per row."""

import numpy as np

from cases import cached, run
from core import mode_set
from fitting import fit_amplitudes
from plotting import lambda_label, plot_sweep_stack, save

NAME        = "09_amplitudes_reg"
N_MAX       = 7
T_FIT       = 100.0
T0_ARRAY    = np.arange(-10.0, 40.0, 0.01)
LAMBDA_LIST = [0.0, 1e-6, 1e-4, 1e-2]   # ridge strengths (lambda^2)
X_LIM       = (T0_ARRAY[0], T0_ARRAY[-1])   # n = 0-3
X_LIM_HIGH  = (0, 22.0)                      # n = 4-7
Y_LOG_PAD   = 0.08
MODES       = mode_set(N_MAX)


def main(case, recompute):
    C_by_lam = cached(f"{NAME}_{case.key}", (N_MAX, T_FIT, LAMBDA_LIST, T0_ARRAY.tolist()),
                      lambda: [fit_amplitudes(case.t, case.h, MODES, T0_ARRAY, T_FIT, lambda_reg=lam)
                               for lam in LAMBDA_LIST], recompute)
    t_td, A_td = case.amplitudes(N_MAX)
    fig = plot_sweep_stack(T0_ARRAY, C_by_lam, [lambda_label(lam) for lam in LAMBDA_LIST], t_td, A_td, case.meta,
                           MODES, N_MAX, X_LIM, X_LIM_HIGH, Y_LOG_PAD, legend_ncol=5)
    save(fig, NAME, case)


if __name__ == "__main__":
    run(main, __doc__)

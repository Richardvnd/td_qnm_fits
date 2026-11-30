"""BayRNR mode selection and amplitudes (median, 25-75% band) of the n <= 3 overtones vs the analytical amplitudes.

Sequential selection of (2,2,n,+-), n <= N_MAX, with white noise at the level of the analytical package's N_int 40k
vs 20k residual just after the bounce. Single column: co-rotating (top), counter-rotating (bottom).
"""

import numpy as np

from bayesian import bayrnr_content, resolution_noise
from cases import cached, run
from plotting import low_overtone_column, save

NAME            = "03_bayesian_content"
N_MAX           = 7          # candidate overtones
N_PLOT          = 3          # overtones drawn
NOISE_DT_BOUNCE = 1.0        # [M] after the bounce, where the resolution residual is sampled
NUM_SAMPLES     = 1000
T_FIT           = 100.0
T0_ARRAY        = np.arange(-10.0, 40.0, 0.5)
QUANTILES       = (0.25, 0.5, 0.75)


def compute(case):
    sigma = resolution_noise(case.package, case.times["t_bounce"] + NOISE_DT_BOUNCE, N_MAX)
    print(f"  resolution noise sigma = {sigma:.3e}", flush=True)
    keep = (case.t >= T0_ARRAY[0] - 10.0) & (case.t <= T0_ARRAY[-1] + T_FIT + 10.0)
    return bayrnr_content(case.t[keep], case.h[keep], sigma ** 2, T0_ARRAY, N_MAX, T_FIT, NUM_SAMPLES,
                          quantiles=QUANTILES)


def plot(case, bands, decay_corrected=True):
    keep = lambda d: {k: v for k, v in d.items() if k[0] <= N_PLOT}
    return low_overtone_column(case, N_PLOT, T0_ARRAY, keep(bands[0.5]), (keep(bands[0.25]), keep(bands[0.75])),
                               **({} if decay_corrected else dict(y_lim=None, decay_corrected=False)))


def main(case, recompute):
    _, bands = cached(f"{NAME}_{case.key}", (N_MAX, NOISE_DT_BOUNCE, NUM_SAMPLES, T_FIT, T0_ARRAY.tolist()),
                      lambda: compute(case), recompute)
    save(plot(case, bands), NAME, case)
    save(plot(case, bands, decay_corrected=False), f"{NAME}_nodecay", case)


if __name__ == "__main__":
    run(main, __doc__)

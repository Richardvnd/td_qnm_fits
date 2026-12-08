# Dynamical Black Hole Spectroscopy: Time-dependent Quasinormal Mode Fits

Code accompanying the paper:

> **Dynamical Black Hole Spectroscopy: Time-dependent Quasinormal Mode Fits**
> Richard Dyer, Gregorio Carullo and Marina De Amicis
> _In preparation._

```bibtex
@article{Dyer:TimeDependentQNM,
    author        = {Dyer, Richard and Carullo, Gregorio and De Amicis, Marina},
    title         = {Dynamical Black Hole Spectroscopy: Time-dependent Quasinormal Mode Fits},
    year          = {2026},
    note          = {In preparation},
}
```

## Overview

This repository contains the code for comparing time-dependent quasinormal
mode (QNM) amplitudes from an analytical ringdown framework against amplitudes
recovered by conventional (static) ringdown fits. We sweep the fit start time
`t0` and track how each overtone amplitude evolves, contrasting least-squares
and Bayesian (BayRNR) fits against the analytical predictions for Regge-Wheeler-
Zerilli (RWZ), numerical relativity and Teukode waveforms.

## Dependencies

- `bayrnr` — Bayesian ringdown fitting and mode selection (`bayrnr.select`),
  used by `03_bayesian_content.py`.
- [`qnm`](https://pypi.org/project/qnm/) — Kerr QNM frequencies and spherical-
  spheroidal mixing coefficients, used directly by the least-squares fits.
- [`sxs`](https://pypi.org/project/sxs/) — SXS catalogue waveforms (scripts
  `07_` and `08_`).
- `numpy`, `scipy`, `matplotlib` (with a LaTeX installation for `text.usetex`).

## Data

The analytical QNM amplitudes are included in this repository. The raw numerical
RWZ and Teukode waveforms are not included, and are available upon request.

- **`data_public/`** (in this repository) — everything needed for the analytical results:
  - **Analytical QNM amplitude packages** —
    `data_public/QNM_amplitude_packages/qnm_l2_m2_{DATASET}_N7/` with `DATASET` in
    `{ID00, ID10}` (quasi-circular inspiral and radial infall). Each contains
    `metadata.json` and `amplitudes.npz`, whose `A_22npm` array holds the complex
    time-dependent amplitude of every overtone, shape (branch +/-, n = 0-7, time).
  - **Higher-resolution package** —
    `data_public/QNM_amplitude_packages_v2/qnm_l2_m2_ID00_N7_Nint40000/`
    (N_int = 40000, used for the noise estimate in `03_`).
  - **Constant-amplitude table** — `data_public/table_l2m2_late_times_r2.5569_ID00.dat`
    (late-time constant QNM amplitudes and redshift terms for ID00).
- **Perturbative waveforms** — the raw perturbative waveforms, produced with the private
  RWZHyp and Teukode codes, are currently private. Scripts that fit the RWZ or Teukode data
  (the `qp`/`rp` variants, `07_`, `08_` and `12_`) need these files.
- **NR** — `SXS:BBH:0305` and `SXS:BBH:3991`, loaded through `sxs.load(...)`
  and cached by `sxs`.

## Scripts

Most figures are made for four data sets, with the variant as the last part of the figure name,
`figs/<script name>_<variant>.pdf`:

| Variant | Data |
| --- | --- |
| `ca` | Quasi-circular (ID00), analytical reconstruction |
| `ra` | Radial infall (ID10), analytical reconstruction |
| `qp` | Quasi-circular (ID00), perturbative (RWZ) data |
| `rp` | Radial infall (ID10), perturbative (RWZ) data |

| Script | Variants | Figure |
| --- | --- | --- |
| `01_amplitudes.py` | all | Least-squares amplitudes vs analytical TD amplitudes, with the late-time constants. |
| `02_mode_stability.py` | all | Stability of the n=0, 1 amplitudes as overtones are added to the fit. |
| `03_bayesian_content.py` | all | BayRNR mode selection and amplitudes, n ≤ 3; also a `_nodecay` version (amplitudes not decay-corrected). |
| `04_mismatch.py` | all | Mismatch vs t0: dynamical, constant and least-squares models. |
| `05_redshift_term.py` | all | Fits with an extra redshift term e^{-t/4M}, n ≤ 3 (same layout as `03_`, also `_nodecay`). |
| `06_waveform_pieces.py` | all | Constant-amplitude and redshift pieces of the waveform. |
| `07_kerr_NR.py` | — | NR (`SXS:BBH:0305`) vs Teukode (Kerr, a=0.6921) amplitudes. Optional argument `retro` (retrograde modes added back, second panel) or `retro_420_520` (also (4,2,0), (5,2,0)). |
| `08_radial_NR.py` | — | Radial infall: analytical amplitudes vs n ≤ 2 news fits (C_h = C_news/|ω|) to RWZ minus its tail and NR (`SXS:BBH:3991`) minus the transferred RWZ tail (style of `07_`; no ridge). |
| `09_amplitudes_reg.py` | all | Least-squares amplitudes for a range of ridge strengths λ². |
| `10_picard.py` | all | Discrete Picard plot of the fit at t0 = 20M. |
| `11_condition_number.py` | — | Regularised condition number vs number of modes. |
| `12_amplitudes_comp.py` | — | Fits to analytical and perturbative data, quasi-circular and radial. |
| `13_const_amplitudes.py` | all | TD amplitudes and fits with the constant (late-time) amplitudes. |
| `14_single_amplitudes.py` | `ca`, `ra` | Single-mode fits of each overtone for a range of fitting windows T. |
| `15_const_fit.py` | `ca`, `ra` | Fits to the constant-amplitude control waveform (`--raw`: without decay correction). |
| `16_redshift_tail.py` | `ca`, `qp` | n ≤ 2 fits with/without the non-QNM correction: an extra e^{-t/4M} term (`ca`), or subtraction of the RWZ branch-cut exponential tail, fitted through the rational QNM filter (`tail.fit_exp_tail`) (`qp`). |
| `17_radial_tail.py` | ra, rp | Radial infall, co-rotating, n ≤ 2, news fits: analytical with/without e^{-t/4M} (ra); RWZ with/without tail removal (rp) (branch-cut exponential tail fitted through the rational filter, `tail.fit_exp_tail`). |
| `18_tail_filter.py` | `ca`, `qp` | The waveform, its rational-filtered version, the tail model (filtered and unfiltered) and the filtered residual after subtracting the tail (`qp`: exponential tail, and `power_qp`: power law fitted from 60M and extrapolated back); waveform and filtered waveform only (`ca`), and the same for the constant table amplitudes (`const_ca`). |

Shared code lives in `core.py` (data loading and the analytical model), `cases.py` (the four
variants, command line and result cache), `fitting.py` (least-squares fits), `bayesian.py`
(BayRNR mode selection), `kerr_bounce.py` (Kerr bounce radii), and `plotting.py`,
`plot_config.py` and `stylesheet.mplstyle` (figure layout and styling).

Run a script from the repository root, e.g.:

```bash
python 01_amplitudes.py                 # all variants
python 01_amplitudes.py --variants ca qp
python 01_amplitudes.py --recompute     # ignore cached fits in cache/
```

Other settings (highest overtone, `t0` grid, regularisation, etc.) are the constants near the
top of each script.

## License

This project is licensed under the terms of the MIT License. See [LICENSE](LICENSE) for details.

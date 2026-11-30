"""The four data sets every figure is made for, a shared command line, and a result cache.

    ca  quasi-circular (ID00), analytical reconstruction
    ra  radial infall  (ID10), analytical reconstruction
    qp  quasi-circular (ID00), perturbative (RWZ) data
    rp  radial infall  (ID10), perturbative (RWZ) data

A figure script defines ``main(case, recompute)`` and ends with ``run(main, __doc__)``; ``python NN_name.py`` makes
every variant, ``--variants ca qp`` a subset, and figures are saved as ``figs/NN_name_<variant>.pdf``.
"""

import argparse
import hashlib
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt

from core import (load_package, load_rwz, analytical_waveform, get_analytical_amplitude, load_constant_amplitudes,
                  package_path, peak_frame_times)

VARIANTS = {"ca": ("ID00", False), "ra": ("ID10", False), "qp": ("ID00", True), "rp": ("ID10", True)}
LABELS = {"ID00": "quasi-circular", "ID10": "radial"}
LS_ANALYTICAL, LS_PERTURBATIVE = "--", ":"   # fit linestyles; analytical amplitudes are solid
CACHE_DIR = Path("cache")


@dataclass
class Case:
    """One variant: the package (``meta``, ``amp``), the data to fit (``t``, ``h``) and how to draw its fits."""
    key: str
    dataset: str
    perturbative: bool
    data_type: str
    meta: dict = field(repr=False)
    amp: dict = field(repr=False)
    t: object = field(repr=False)
    h: object = field(repr=False)

    @property
    def package(self):
        return package_path(self.dataset)

    @property
    def radial(self):
        return self.dataset == "ID10"

    @property
    def fit_ls(self):
        return LS_PERTURBATIVE if self.perturbative else LS_ANALYTICAL

    @property
    def label(self):
        return f"{LABELS[self.dataset]}, {'perturbative' if self.perturbative else 'analytical'}"

    @property
    def times(self):
        return peak_frame_times(self.meta)

    def amplitudes(self, n_max):
        """(t, A) analytical time-dependent amplitudes."""
        return get_analytical_amplitude(self.amp, self.meta, n_max)

    def constants(self, n_max, kind="constant"):
        """Table constants, shape (2, n_max + 1) (NaN where the table stops; ID10 has n <= 6)."""
        return load_constant_amplitudes(self.meta, n_max, kind, self.data_type)


def load_case(key, data_type="strain"):
    dataset, perturbative = VARIANTS[key]
    meta, amp = load_package(package_path(dataset), data_type)
    if perturbative:
        t, h = load_rwz(package_path(dataset), data_type, meta)
    else:
        if data_type != "strain":
            raise ValueError("the analytical reconstruction is built for strain only")
        t, h = analytical_waveform(meta, amp)
    return Case(key, dataset, perturbative, data_type, meta, amp, t, h)


def cached(name, settings, compute, recompute=False):
    """``compute()``, stored in cache/<name>_<hash of settings>.pkl and reused while ``settings`` are unchanged."""
    path = CACHE_DIR / f"{name}_{hashlib.sha256(repr(settings).encode()).hexdigest()[:12]}.pkl"
    if path.exists() and not recompute:
        with open(path, "rb") as f:
            return pickle.load(f)
    result = compute()
    CACHE_DIR.mkdir(exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(result, f)
    return result


def run(main, doc, variants=tuple(VARIANTS), data_type="strain"):
    """Command line: run ``main(case, recompute)`` for each requested variant."""
    parser = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variants", nargs="+", choices=variants, default=list(variants))
    parser.add_argument("--recompute", action="store_true", help="ignore cached results")
    args = parser.parse_args()
    for key in args.variants:
        print(f"── {key} ──", flush=True)
        main(load_case(key, data_type), args.recompute)
        plt.close("all")

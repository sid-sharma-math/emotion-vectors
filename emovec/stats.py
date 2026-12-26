"""Small numpy-only statistics helpers (no torch, so analyses can be re-run anywhere)."""
from __future__ import annotations

import numpy as np


def boot_mean(x, n_boot=10000, level=0.95, seed=0):
    """Mean of x with a percentile bootstrap confidence interval. x: 1-D, the sample units
    (sets or sentences, never single tokens). Returns dict(mean, lo, hi, n)."""
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(1)
    a = (1 - level) / 2
    return dict(mean=float(x.mean()), lo=float(np.quantile(means, a)),
                hi=float(np.quantile(means, 1 - a)), n=int(len(x)))


def boot_ratio(num, den, n_boot=10000, level=0.95, seed=0):
    """mean(num) / mean(den), resampling the paired units together."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), size=(n_boot, len(num)))
    r = num[idx].mean(1) / den[idx].mean(1)
    a = (1 - level) / 2
    return dict(ratio=float(num.mean() / den.mean()), lo=float(np.quantile(r, a)),
                hi=float(np.quantile(r, 1 - a)), n=int(len(num)))

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata, spearmanr


def _std_ranks(v: np.ndarray) -> np.ndarray:
    r = rankdata(v)
    return (r - r.mean()) / r.std()


def _fit(y, X):
    X1 = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(X1, y, rcond=None)
    resid = y - X1 @ beta
    r2 = 1 - resid.var() / y.var()
    return beta[1:], r2


def rank_regression(overlap, crowd, drift_cap, n_boot: int = 1000, seed: int = 0) -> dict:
    overlap, crowd, drift_cap = map(np.asarray, (overlap, crowd, drift_cap))
    keep = ~np.isnan(drift_cap)
    y, c, d = overlap[keep], crowd[keep], drift_cap[keep]
    Y, X = _std_ranks(y), np.column_stack([_std_ranks(c), _std_ranks(d)])
    beta, r2 = _fit(Y, X)
    rng = np.random.default_rng(seed)
    boots = np.empty((n_boot, 2))
    m = len(y)
    for b in range(n_boot):
        idx = rng.integers(0, m, m)
        boots[b], _ = _fit(_std_ranks(y[idx]), np.column_stack([_std_ranks(c[idx]), _std_ranks(d[idx])]))
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    return {
        "beta_crowd": float(beta[0]), "beta_crowd_lo": float(lo[0]), "beta_crowd_hi": float(hi[0]),
        "beta_drift": float(beta[1]), "beta_drift_lo": float(lo[1]), "beta_drift_hi": float(hi[1]),
        "r2": float(r2),
        "rho_crowd_drift": float(spearmanr(c, d).statistic),
        "rho_overlap_crowd": float(spearmanr(y, c).statistic),
        "rho_overlap_drift": float(spearmanr(y, d).statistic),
        "n_used": int(m), "n_excluded": int((~keep).sum()),
    }

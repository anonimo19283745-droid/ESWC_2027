from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import torch

from config import K

K_PRIMES = (10, 20, 50, 100, 500)
TAU_MULTS = (0.5, 1.0, 2.0)


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def normalize_rows(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=1, keepdim=True).clamp_min(1e-12)


def standardized_scores(xn_batch: torch.Tensor, xn_all: torch.Tensor, cols: torch.Tensor,
                        return_stats: bool = False):
    n = xn_all.shape[0]
    s = xn_batch @ xn_all.T
    rows = torch.arange(s.shape[0], device=s.device)
    s_self = s[rows, cols]
    mu = (s.sum(1) - s_self) / (n - 1)
    s[rows, cols] = mu
    sd = (((s - mu[:, None]) ** 2).sum(1) / (n - 1)).sqrt()
    z = (s - mu[:, None]) / sd[:, None]
    z[rows, cols] = float("-inf")
    if return_stats:
        return z, s, mu, sd
    return z


def neighborhoods(zs: list[torch.Tensor], kmax: int, k: int = K):
    B, n = zs[0].shape
    ar = torch.arange(n, dtype=torch.int32, device=zs[0].device).unsqueeze(0).expand(B, n)
    tops, zk, ranks0 = [], [], []
    for z in zs:
        vals, idx = torch.sort(z, dim=1, descending=True)
        tops.append(idx[:, :kmax].contiguous())
        zk.append(vals[:, k - 1].clone())
        r = torch.empty((B, n), dtype=torch.int32, device=z.device)
        r.scatter_(1, idx, ar)
        ranks0.append(r)
        del vals, idx
    return tops, zk, ranks0


def pair_sets(tops, ranks0, i: int, j: int, k: int = K):
    ti, tj = tops[i][:, :k], tops[j][:, :k]
    r_ti_in_j = ranks0[j].gather(1, ti)
    r_tj_in_i = ranks0[i].gather(1, tj)
    return ti, tj, r_ti_in_j, r_tj_in_i, r_ti_in_j < k, r_tj_in_i >= k


def set_means(a_i: torch.Tensor, a_j: torch.Tensor, ti, tj, shared, only_j, k: int = K):
    d_ti = (a_i.gather(1, ti) - a_j.gather(1, ti)).abs()
    d_tj = (a_i.gather(1, tj) - a_j.gather(1, tj)).abs()
    n_cap = shared.sum(1)
    union = (d_ti.sum(1) + (d_tj * only_j).sum(1)) / (2 * k - n_cap)
    cap = torch.where(n_cap > 0, (d_ti * shared).sum(1) / n_cap.clamp_min(1),
                      torch.full_like(union, float("nan")))
    return union, cap


def consensus_topk(zs: list[torch.Tensor], i: int, j: int, k: int = K):
    others = [r for r in range(len(zs)) if r not in (i, j)]
    if not others:
        return None
    zbar = torch.stack([zs[r] for r in others]).mean(0)
    return torch.topk(zbar, k, dim=1).indices


@dataclass
class BatchOut:
    overlap: np.ndarray
    drift: np.ndarray
    drift_cap: np.ndarray
    drift_cons: np.ndarray
    gaps: np.ndarray
    ranks: np.ndarray


def batch_pass1(zs: list[torch.Tensor], k: int = K, k_primes=K_PRIMES) -> BatchOut:
    n_runs = len(zs)
    B, n = zs[0].shape
    kmax = max(k_primes)
    assert kmax < n, "k' must be smaller than the number of entities"
    dev = zs[0].device
    tops, zk, ranks0 = neighborhoods(zs, kmax, k)

    pairs = list(combinations(range(n_runs), 2))
    P = len(pairs)
    overlap = torch.empty((B, P, len(k_primes)), device=dev)
    drift = torch.empty((B, P), device=dev)
    drift_cap = torch.empty((B, P), device=dev)
    drift_cons = torch.full((B, P), float("nan"), device=dev)
    gaps = torch.full((B, 2 * P, k), float("nan"), device=dev)
    lranks = torch.zeros((B, 2 * P, k), dtype=torch.int32, device=dev)

    for p, (i, j) in enumerate(pairs):
        for q, kp in enumerate(k_primes):
            overlap[:, p, q] = (ranks0[j].gather(1, tops[i][:, :kp]) < kp).sum(1).float() / kp
        ti, tj, r_ti_in_j, r_tj_in_i, shared, only_j = pair_sets(tops, ranks0, i, j, k)
        zj_ti, zi_tj = zs[j].gather(1, ti), zs[i].gather(1, tj)
        drift[:, p], drift_cap[:, p] = set_means(zs[i], zs[j], ti, tj, shared, only_j, k)
        cons = consensus_topk(zs, i, j, k)
        if cons is not None:
            drift_cons[:, p] = (zs[i].gather(1, cons) - zs[j].gather(1, cons)).abs().mean(1)
        lost_ij = ~shared
        lost_ji = only_j
        gaps[:, 2 * p] = torch.where(lost_ij, zk[j][:, None] - zj_ti, gaps[:, 2 * p])
        gaps[:, 2 * p + 1] = torch.where(lost_ji, zk[i][:, None] - zi_tj, gaps[:, 2 * p + 1])
        lranks[:, 2 * p] = torch.where(lost_ij, r_ti_in_j + 1, lranks[:, 2 * p])
        lranks[:, 2 * p + 1] = torch.where(lost_ji, r_tj_in_i + 1, lranks[:, 2 * p + 1])

    return BatchOut(*(t.cpu().numpy() for t in (overlap, drift, drift_cap, drift_cons, gaps, lranks)))


def batch_crowd(zs: list[torch.Tensor], thresholds: list[float], k: int = K) -> np.ndarray:
    out = torch.zeros((zs[0].shape[0], len(thresholds)), device=zs[0].device)
    for z in zs:
        zk = torch.topk(z, k, dim=1).values[:, -1]
        for q, t in enumerate(thresholds):
            out[:, q] += ((z >= (zk - t)[:, None]).sum(1) - k).float()
    return (out / len(zs)).cpu().numpy()


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    x = normalize_rows(x.double())
    y = normalize_rows(y.double())
    x = x - x.mean(0, keepdim=True)
    y = y - y.mean(0, keepdim=True)
    num = (y.T @ x).norm() ** 2
    den = (x.T @ x).norm() * (y.T @ y).norm()
    return float(num / den)


@dataclass
class RQ1Result:
    overlap: np.ndarray
    drift: np.ndarray
    drift_cap: np.ndarray
    drift_cons: np.ndarray
    gaps: np.ndarray
    lost_ranks: np.ndarray
    tau: float
    crowd: np.ndarray
    cka: np.ndarray
    pairs: list = field(default_factory=list)
    k_primes: tuple = K_PRIMES
    tau_mults: tuple = TAU_MULTS

    def rescue_counts(self, mult: float):
        lost = ~np.isnan(self.gaps)
        den = lost.sum((1, 2))
        with np.errstate(invalid="ignore"):
            num = (np.nan_to_num(self.gaps, nan=np.inf) <= mult * self.tau).sum((1, 2))
        return num, den


def compute_rq1(runs: list[np.ndarray], batch_size: int = 512, k: int = K,
                k_primes=K_PRIMES, tau_mults=TAU_MULTS, verbose: bool = True) -> RQ1Result:
    dev = _device()
    xs = [normalize_rows(torch.as_tensor(r, dtype=torch.float32, device=dev)) for r in runs]
    n = xs[0].shape[0]
    k_primes = tuple(kp for kp in k_primes if kp < n)
    pairs = list(combinations(range(len(xs)), 2))

    def zs_for(b0, b1):
        cols = torch.arange(b0, b1, device=dev)
        return [standardized_scores(x[b0:b1], x, cols) for x in xs]

    outs = []
    for b0 in range(0, n, batch_size):
        b1 = min(n, b0 + batch_size)
        outs.append(batch_pass1(zs_for(b0, b1), k, k_primes))
        if verbose and (b0 // batch_size) % 20 == 0:
            print(f"  pass 1: {b1}/{n}", flush=True)
    cat = lambda name: np.concatenate([getattr(o, name) for o in outs])
    overlap, drift, drift_cap, drift_cons, gaps, lranks = (
        cat(a) for a in ("overlap", "drift", "drift_cap", "drift_cons", "gaps", "ranks"))
    del outs

    tau = float(np.nanmedian(drift_cap))
    thresholds = [m * tau for m in tau_mults]
    crowd = []
    for b0 in range(0, n, batch_size):
        b1 = min(n, b0 + batch_size)
        crowd.append(batch_crowd(zs_for(b0, b1), thresholds, k))
    crowd = np.concatenate(crowd)

    cka = np.array([linear_cka(xs[i], xs[j]) for i, j in pairs])
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return RQ1Result(overlap, drift, drift_cap, drift_cons, gaps, lranks, tau, crowd, cka, pairs,
                     tuple(k_primes), tuple(tau_mults))
